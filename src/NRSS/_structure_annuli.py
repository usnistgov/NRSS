"""Prepared coherent finite assemblies integrated over transverse annuli."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
import xarray as xr

from . import structure
from ._annular_aperture import aperture_intervals, aperture_moments, detector_planes, transverse_area
from ._beam import BeamFrame
from ._detector_geometry import HC_EV_NM
from ._morphology_hdf5 import json_record
from .backends._cupy_rays import _cross_powers, _polarized_field
from .backends._cupy_structure import _source_bytes
from .backends._cupy_structure_fields import signed_ring_tensor, spatial_basis, tensor_rows
from .backends._cupy_structure_options import check_morphology, check_options, host_coefficients


PAYLOAD = "transverse_annulus_optical_harmonics"
_COMPONENTS = tuple(range(6))
_MAX_ANGLE = 8192
_MAX_RADIAL = 128
_AREA_TOLERANCE = .001
_MAX_POSITION_TILE = 4096
_CPU_POSITION_CACHE_BYTES = 3*2**20


@dataclass
class AnnularResult:
    dataset: xr.Dataset

    def to_xarray(self):
        return self.dataset.copy(deep=True)

    def to_backend_array(self):
        return np.stack([self.dataset[name].values for name in ("I","I_para","I_perp")],axis=1)


def annuli(rho_edges_nm_inv, *, wedge_deg=90., wedge_azimuth_deg=0.):
    """Specify contiguous transverse edges or a list of disjoint edge pairs."""
    edges = np.asarray(rho_edges_nm_inv, dtype=np.float64)
    if edges.ndim == 1 and len(edges) >= 2:
        edges = np.column_stack((edges[:-1],edges[1:]))
    if (edges.ndim != 2 or edges.shape[1] != 2 or not len(edges)
            or not np.isfinite(edges).all() or edges[0,0] < 0.
            or np.any(edges[:,0] >= edges[:,1]) or np.any(edges[:-1,1] > edges[1:,0])):
        raise ValueError("Supply increasing nonnegative transverse edges or disjoint pairs of edges in nm^-1.")
    if not 0 < float(wedge_deg) <= 180 or not math.isfinite(float(wedge_azimuth_deg)):
        raise ValueError("Choose opposite sector widths in (0, 180] degrees and a finite wedge azimuth.")
    return dict(rho_edges_nm_inv=tuple(map(tuple,edges.tolist())), wedge_deg=float(wedge_deg),
                wedge_azimuth_deg=float(wedge_azimuth_deg)%180.)


def normalize(spec):
    if not isinstance(spec, Mapping):
        raise ValueError("Specify structure_annuli with NRSS.structure.annuli.")
    return annuli(**spec)


def validate_options(options):
    check_options(options)
    if (options.get("k_in",(0.,0.,1.)) != (0.,0.,1.)
            or options.get("powder","none") not in ("none","2d")
            or "sample_rotation_angles" in options):
        raise ValueError("Transverse annuli require one normal-incidence lab field and beam-axis 2D powder.")
    if any(key in options for key in ("virtual_z_pad_to","virtual_3d_pad_to")):
        raise ValueError("Transverse annuli use the occupied motif. Remove virtual padding.")
    detector = options.get("detector")
    if detector is not None:
        detector_planes(BeamFrame.build(),detector)


@lru_cache(maxsize=16)
def _gauss(n):
    return np.polynomial.legendre.leggauss(n)


@lru_cache(maxsize=64)
def _radial_rows(source_size, target_size):
    return _radial_at(source_size,_gauss(target_size)[0])


def _radial_at(source_size, x):
    g,w = _gauss(source_size)
    weights = (-1.)**np.arange(len(g))*np.sqrt((1-g*g)*w)
    delta = x[:,None]-g
    hits = delta == 0.
    rows = weights/np.where(hits,1.,delta)
    rows[hits.any(1)] = hits[hits.any(1)]
    return rows/rows.sum(axis=1,keepdims=True)


def _periodic_interpolation(xp, rows, count, shift):
    n = rows.shape[-1]
    modes = xp.fft.rfft(rows,axis=-1)*(count/n)
    if count > n and n%2 == 0:
        modes[...,-1] *= .5
    if shift:
        modes *= xp.exp((2j*np.pi*shift/count)*xp.arange(modes.shape[-1]))
    return xp.fft.irfft(modes,n=count,axis=-1)


def _interpolate(xp, bank, nr, na, shift, *, coordinates=None):
    radial_rows = (_radial_rows(bank.shape[0],nr) if coordinates is None
                   else _radial_at(bank.shape[0],coordinates))
    g = xp.asarray(radial_rows)
    radial = g @ xp.asarray(bank).transpose(2,0,1)
    return _periodic_interpolation(xp,radial,na,shift).transpose(1,2,0)


def _radius(low, high, count):
    return (high+low)/2+(high-low)/2*_gauss(count)[0]


def _xy(xp, radius, count, shift, field):
    beta = (xp.arange(count,dtype=xp.float64)+shift)*(2*np.pi/count)
    e0 = xp.asarray(field)
    e1 = xp.asarray((-field[1],field[0],0.))
    xy = xp.asarray(radius)[:,None,None]*(xp.cos(beta)[:,None]*e0[:2]+xp.sin(beta)[:,None]*e1[:2])
    return xy,beta,e0,e1


def _signed_q(xp, xy, radius, k):
    r = xp.asarray(radius)
    z = -r*r/(k+xp.sqrt(xp.maximum(0.,k*k-r*r)))
    return xp.concatenate((xy,xp.broadcast_to(z[:,None,None],(*xy.shape[:2],1))),axis=2)


def _source(xp, tensor, pitch, radius, count, shift, k, field, workspace):
    xy,beta,e0,e1 = _xy(xp,radius,count,shift,field)
    q = _signed_q(xp,xy,radius,k)
    signed = signed_ring_tensor(xp,q,tensor,pitch,workspace_bytes=workspace)
    outgoing = q.reshape(-1,3)/k
    outgoing[:,2] += 1.
    a,b,c = _cross_powers(_polarized_field(signed,_COMPONENTS,e0,xp),
                         _polarized_field(signed,_COMPONENTS,e1,xp),outgoing.T,xp)
    a,b,c = (v.reshape(len(radius),count) for v in ((a+b)/2,(a-b)/2,c/2))
    return xp.stack((a,b*xp.cos(2*beta)+c*xp.sin(2*beta),
                     b*xp.sin(2*beta)-c*xp.cos(2*beta)),axis=-1)*(k*k/(4*np.pi))**2


def _to_host(xp, array):
    return array if xp is np else xp.asnumpy(array)


def _banks(xp,tensor,pitch,lo,hi,k,field,workspace,stats,*,radial_source=None):
    if hi <= lo:
        return np.empty((0,0,3)),np.empty((0,0,3))
    if radial_source is None:
        nz,ny,nx = tensor.shape[1:]
        diameter = pitch*math.hypot(nx-1,ny-1)
        na = 2**math.ceil(math.log2(max(32,hi*diameter+8)))
    else:
        nz,ny,nx = 1,1,1
        diameter = 2*float(radial_source.morphology._data["r_nm"].ravel()[-1])
        na = 8
    nr = max(6,math.ceil((hi-lo)*diameter/2)+4)
    while True:
        fine_nr,fine_na = nr+4,2*na
        nodes = (fine_nr+1)*fine_na
        terms = (fine_nr+1)*nz*ny*nx+nodes*ny*nx
        if fine_nr >= _MAX_RADIAL or fine_na >= _MAX_ANGLE or terms > 2**29 or nodes*256 > workspace:
            raise ValueError("Accurate annular optical sampling exceeds its work or memory budget. "
                             "Reduce the motif or annulus width, or increase max_bytes.")
        def signed(a,b,c):
            rho = _radius(lo,hi,a)
            if radial_source is not None:
                stats["optical_nodes"] += a
                return radial_source.annular_harmonics(rho,b,k,field)
            stats["optical_nodes"] += a*b
            return _source(xp,tensor,pitch,rho,b,c,k,field,workspace)
        coarse = signed(nr,na,0.)
        fine = signed(fine_nr,fine_na,0.)
        third = signed(fine_nr+1,fine_na,.5)
        pred = _interpolate(xp,coarse,fine_nr+1,fine_na,.5)
        pred_fine = _interpolate(xp,fine,fine_nr+1,fine_na,.5)
        stats["interpolation_ffts"] += 2
        scale = xp.max(xp.abs(third),axis=(0,1))
        scale = xp.maximum(scale,scale[0]*1e-10)
        scale = xp.where(scale>0.,scale,1.)
        error = xp.maximum(xp.max(xp.abs(pred-third),axis=(0,1)),
                           xp.max(xp.abs(pred_fine-third),axis=(0,1)))/scale
        if bool(xp.all(error <= 1e-4)):
            stats["max_optical_node_error"] = max(stats["max_optical_node_error"],float(xp.max(error)))
            return _to_host(xp,fine),_to_host(xp,coarse)
        nr,na = fine_nr,fine_na


def _cap(energy,pitch,cap):
    k = 2*np.pi*energy/HC_EV_NM
    limit = k if pitch is None else min(k,np.pi/pitch)
    if cap is not None and cap < np.sqrt(2)*k:
        limit = min(limit,cap*np.sqrt(1-(cap/(2*k))**2))
    return limit


def _geometry_intervals(meta,lo,hi,k):
    spec = meta["annuli"]
    return aperture_intervals(lo,hi,k,meta["field"],np.asarray(meta["planes"]).reshape(-1,3),
                              spec["wedge_deg"],spec["wedge_azimuth_deg"])


def _recover_geometry(meta):
    spec = meta["annuli"]
    planes = np.asarray(meta["planes"]).reshape(-1,3)
    args = (meta["field"],planes,spec["wedge_deg"],spec["wedge_azimuth_deg"])
    bounds = spec["rho_edges_nm_inv"]
    area,instrument = [],[]
    for i,e in enumerate(dict.fromkeys(meta["energies"])):
        k = 2*np.pi*e/HC_EV_NM
        area.append([transverse_area(lo,meta["stops"][i][j],k,*args).tolist()
                     for j,(lo,_) in enumerate(bounds)])
        instrument.append([transverse_area(lo,min(hi,k),k,*args).tolist() for lo,hi in bounds])
    meta.update(area=area,instrument_area=instrument,aperture_schema=2)


def _meta(morph,host,spec,limit):
    from ._structure_response import _morphology_hash

    opts = morph._backend_options
    if morph.PhysSize is None:
        from ._radial_observation import _identity

        identity = _identity(morph)
        pitch = None
        energies = tuple(map(float,morph._config.get("Energies",())))
        default_angle = 0.
    else:
        pitch = float(morph.PhysSize)
        identity = dict(origin="occupied_voxel_center",pitch_nm=pitch,shape_zyx=tuple(morph.NumZYX),
                        source_sha256=_morphology_hash(morph))
        energies = tuple(map(float,morph.Energies))
        default_angle = morph.EAngleRotation[0]
    beam = BeamFrame.build(polarization=opts.get("polarization"),
                           angle_deg=opts.get("polarization_angle_deg",default_angle))
    planes = detector_planes(beam,opts.get("detector"))
    field = beam.electric_field
    wedge,azimuth = spec["wedge_deg"],spec["wedge_azimuth_deg"]
    bounds = spec["rho_edges_nm_inv"]
    full_area = [
        (np.pi*(hi-lo)*(hi+lo)*np.array((1.,wedge/180.,wedge/180.))).tolist() for lo,hi in bounds
    ]
    stops = []
    for e in dict.fromkeys(energies):
        cap = _cap(e,pitch,opts.get("q_max"))
        stops.append([min(hi,cap) for lo,hi in bounds])
    identity.update(normalization="per_site")
    meta = dict(version=1,payload=PAYLOAD,host=host,energies=energies,field=tuple(field),
                planes=planes.reshape(-1,3).tolist(),annuli=spec,stops=stops,
                requested_area=[full_area for _ in stops],max_bytes=limit,**identity)
    _recover_geometry(meta)
    return meta


def _diagnostics():
    return dict(optical_nodes=0,interpolation_ffts=0,max_optical_node_error=0.,
                max_source_block_bytes=0,device_to_host_transfers=0,device_to_host_bytes=0)


def _batches(morph,host,xp,meta,stats):
    energies = tuple(dict.fromkeys(meta["energies"]))
    source_bytes = _annular_source_bytes(morph)
    workspace = min(16*2**20,meta["max_bytes"]-source_bytes)
    if workspace < 2**16:
        raise ValueError("The annulus memory budget cannot hold its optical basis and a signed tile. "
                         "Increase max_bytes or reduce the motif.")
    sampler = None
    if morph.PhysSize is None:
        from ._radial_observation import _RadialSampler

        sampler = _RadialSampler(morph,energies,workspace)
    else:
        runtime = morph._backend_runtime
        recorder = runtime._segment_recorder(morph,xp)
        basis = spatial_basis(runtime,morph,xp,energies,host_coefficients(morph,host,energies),recorder)
    bounds = meta["annuli"]["rho_edges_nm_inv"]
    # Work with one annulus across energies, preserving only one live optical tensor.
    # Cache coefficient rows, not complex per-energy voxel volumes.
    for j,(lo,_) in enumerate(bounds):
        block = []
        for i,e in enumerate(energies):
            k = 2*np.pi*e/HC_EV_NM
            hi = meta["stops"][i][j]
            if sampler is None:
                tensor = tensor_rows(xp,basis,i)
            else:
                sampler.start_energy(i)
                tensor = None
            pair = _banks(xp,tensor,meta.get("pitch_nm"),lo,hi,k,meta["field"],workspace,stats,
                          radial_source=sampler)
            del tensor
            block.append(pair)
            if xp is not np and pair[0].size:
                stats["device_to_host_transfers"] += 2
                stats["device_to_host_bytes"] += sum(a.nbytes for a in pair)
        size = sum(a.nbytes for pair in block for a in pair)
        if size > workspace:
            raise ValueError("The annulus memory budget cannot retain one optical block. Increase max_bytes.")
        stats["max_source_block_bytes"] = max(stats["max_source_block_bytes"],size)
        yield j,block
        del block


def _annular_source_bytes(morph):
    return 0 if morph.PhysSize is None else _source_bytes(morph,tuple(morph.NumZYX))


def _preflight(morph, host, xp, spec, max_bytes):
    spec = normalize(spec)
    opts = morph._backend_options
    if morph.PhysSize is None:
        from numbers import Integral

        if isinstance(max_bytes,bool) or not isinstance(max_bytes,Integral) or max_bytes < 1:
            raise ValueError("max_bytes must be a positive integer.")
        if len(morph.case_ids) != 1 or host != "exterior" or not np.size(morph._config.get("Energies", ())):
            raise ValueError("A radial annulus requires one case, host='exterior' and requested energies.")
        if (tuple(opts.get("k_in",(0.,0.,1.))) != (0.,0.,1.)
                or opts.get("powder") not in (None,"2d") or opts.get("powder_axis","beam") != "beam"
                or opts.keys() & {"sample_rotation_angles","virtual_z_pad_to","virtual_3d_pad_to","structure_sampling"}):
            raise ValueError("A radial annulus requires normal incidence without poses, padding or compact FFT sampling.")
        if morph._uses_fixed_euler:
            raise ValueError("Radial annuli require a spherical optic-axis distribution. Use a fixed detector for Euler order.")
        cap = opts.get("q_max")
        if cap is not None and (not math.isfinite(cap) or cap <= 0.):
            raise ValueError("q_max must be finite and positive.")
        with morph._stream(None) as active:
            if active is not None:
                morph.wait_on(active)
            morph._columns(morph._config["Energies"])
    else:
        validate_options(opts)
        check_morphology(morph,host)
        if isinstance(host,int):
            morph.check_materials()
    limit = max_bytes if xp is np else min(max_bytes,xp.cuda.runtime.memGetInfo()[0]//3)
    if limit-_annular_source_bytes(morph) < 2**16:
        raise ValueError("The annulus memory budget cannot hold its optical basis and a signed tile. "
                         "Increase max_bytes or reduce the motif.")
    return _meta(morph,host,spec,limit)


def _preflight_factors(meta,factors):
    tables = [dict(factor.parameters) for factor in factors if factor.kind == "table"]
    if not tables:
        return
    for i,energy in enumerate(dict.fromkeys(meta["energies"])):
        k = 2*np.pi*energy/HC_EV_NM
        for j,(low,_) in enumerate(meta["annuli"]["rho_edges_nm_inv"]):
            hi = meta["stops"][i][j]
            if hi > low and meta["area"][i][j][0] > 0.:
                intervals = _geometry_intervals(meta,low,hi,k)
                if intervals:
                    _check_table_support(tables,(intervals[0][0],intervals[-1][1]),k)


def _table_argument(radius,k,radial):
    if radial == "rho":
        return radius
    return radius*np.sqrt(2/(1+np.sqrt(np.maximum(0.,1-(radius/k)**2))))


def _check_table_support(tables,bounds,k):
    radius = np.asarray(bounds)
    for table in tables:
        if table["tail"] == "unity":
            continue
        lower,upper = _table_argument(radius,k,table["radial"])
        axis = table["q_nm_inv"]
        # Permit roundoff at an exact mapped endpoint, without a finite gap.
        if np.nextafter(lower,np.inf) < axis[0] or np.nextafter(upper,-np.inf) > axis[-1]:
            raise ValueError("Structure table lacks required annular support. Extend the range or declare a unity tail.")


def prepare(morph,host,xp,spec,max_bytes,*,factors=()):
    from ._structure_response import PreparedResponse

    meta = _preflight(morph,host,xp,spec,max_bytes)
    _preflight_factors(meta,factors)
    stats = _diagnostics()
    banks = [{} for _ in dict.fromkeys(meta["energies"])]
    retained = 0
    available = meta["max_bytes"]-_annular_source_bytes(morph)
    for j,block in _batches(morph,host,xp,meta,stats):
        retained += sum(a.nbytes for pair in block for a in pair)
        if retained > available:
            raise ValueError("The annulus response exceeds max_bytes. Use structure.stream for bounded source blocks.")
        for bank,(fine,check) in zip(banks,block,strict=True):
            bank[f"fine_{j}"],bank[f"check_{j}"] = fine,check
    meta["preparation"] = stats
    return PreparedResponse(meta,banks,{})


def _extent(factor):
    p = dict(factor.parameters)
    if factor.kind == "coordinates":
        return np.ptp(np.asarray(p["xyz_nm"]),axis=0)
    if factor.kind == "lattice":
        v = np.asarray(p["vectors_nm"])
        basis = np.asarray(p["fractional_basis"]) @ v
        return (np.asarray(p["repeats"])-1) @ abs(v)+np.ptp(basis,axis=0)
    if factor.kind == "hardsphere":
        return np.repeat(2*p["radius_nm"],3)
    return np.zeros(3)


def _grid(pairs, factors, low, high):
    ext = np.max([_extent(f) for f in factors],axis=0)
    lateral = math.hypot(*ext[:2])
    nr = max(8,math.ceil((high-low)*(lateral+ext[2])/8)+6)
    na = max(64,math.ceil(.35*high*lateral)+8,max(p[0].shape[1]+2 for p in pairs))
    return nr,4*math.ceil(na/4)


def _finite_compare(first,second,area):
    # Ratios apply only to resolved, geometrically present powers.
    a,b = first[...,:3],second[...,:3]
    scale = np.maximum(abs(a),abs(b))
    live = (area>0.) & (scale>np.max(scale,axis=-1,keepdims=True)*1e-12)
    drift = np.divide(abs(a-b),scale,out=np.zeros_like(scale),where=live)
    aa,ab = (_anisotropy(data[...,:3],area) for data in (first,second))
    difference = np.where(np.isfinite(aa)&np.isfinite(ab),abs(aa-ab),0.)
    return float(np.max(drift)),float(np.max(difference))


def _anisotropy(mass,area):
    means = np.divide(mass,area,out=np.full_like(mass,np.nan),where=area>0.)
    x,y = means[...,1],means[...,2]
    return np.divide(x-y,x+y,out=np.full_like(x,np.nan),where=x+y>0.)


def _planar(factor):
    """Whether scalar positional power depends on common transverse q only."""
    p = dict(factor.parameters)
    if factor.kind == "coordinates":
        return np.ptp(np.asarray(p["xyz_nm"])[:,2]) == 0.
    if factor.kind == "lattice":
        dz = np.asarray(p["vectors_nm"])[:,2]
        return (not np.any(dz[np.asarray(p["repeats"])>1])
                and np.ptp(np.asarray(p["fractional_basis"]) @ dz) == 0.)
    return factor.kind == "unity" or (factor.kind == "table" and p["radial"] == "rho")


def _position_plan(xp,factors):
    grouped,other = {},[]
    for i,factor in enumerate(factors):
        p = dict(factor.parameters)
        if factor.kind == "lattice" and len(p["fractional_basis"]) <= 8:
            key = (len(p["repeats"]),len(p["fractional_basis"]))
            grouped.setdefault(key,[]).append((i,p["vectors_nm"],p["repeats"],p["fractional_basis"]))
        else:
            other.append((i,factor))
    lattices = []
    per_node = 16*len(factors)
    for (dim,sites),part in grouped.items():
        i,vectors,repeats,basis = zip(*part,strict=True)
        v = np.asarray(vectors)
        positions = np.asarray(basis) @ v
        positions -= positions[:,:1,:]
        xyz = xp.asarray(positions.transpose(0,2,1)) if sites>1 else None
        lattices.append((xp.asarray(i),xp.asarray(v.transpose(0,2,1)),xp.asarray(repeats)[:,None,:],xyz))
        per_node += len(i)*(48*dim+64*sites)
    for _,factor in other:
        params = dict(factor.parameters)
        sites = len(params.get("xyz_nm",params.get("fractional_basis",())))
        per_node += 64*max(1,min(sites,512))
    return other,lattices,len(factors),per_node


def _contract_tile(xp,plan,q,projected):
    other,lattices,count,_ = plan
    weights = xp.empty((count,len(q)),dtype=xp.float64)
    for i,vectors,repeats,positions in lattices:
        w = structure._lattice_chains(xp,q @ vectors,repeats)
        if positions is not None:
            phase = q @ positions
            phase -= (2*np.pi)*xp.rint(phase/(2*np.pi))
            w *= xp.abs(xp.exp(-1j*phase).sum(axis=-1))**2/positions.shape[-1]
        weights[i] = w
    for i,factor in other:
        weights[i] = structure._weights(factor,q,xp)
    return weights @ projected


def _accumulate_tile(xp,plan,q,projected,stats):
    error = MemoryError if xp is np else xp.cuda.memory.OutOfMemoryError
    try:
        return _contract_tile(xp,plan,q,projected)
    except error:
        if len(q) == 1:
            raise
    stats["positional_retries"] += 1
    middle = len(q)//2
    return (_accumulate_tile(xp,plan,q[:middle],projected[:middle],stats)
            + _accumulate_tile(xp,plan,q[middle:],projected[middle:],stats))


def _interval_nodes(intervals,n):
    lower,upper = np.asarray(intervals).T
    center,half = (lower+upper)/2,(upper-lower)/2
    u,w = _gauss(n)
    return (center[:,None]+half[:,None]*u).ravel(),(half[:,None]*w).ravel()


def _area_error(estimate,reference):
    return float(np.max(np.divide(abs(estimate-reference),reference,out=np.zeros_like(reference),
                                  where=reference>0.)))


def _replay_grid(xp,meta,factors,indices,pairs,lo,hi,nr,na,shift,stats,*,check,intervals=None,areas=None):
    radius,weight = _interval_nodes(intervals or ((lo,hi),),nr)
    coordinates = (radius-(hi+lo)/2)*(2/(hi-lo)) if intervals is not None else None
    nr = len(radius)
    stride = 12 if check else 6
    dense_bytes = nr*na*(64+(48+16*stride)*len(indices)+224)
    if dense_bytes >= meta.get("max_bytes",256*2**20):
        raise ValueError("Annulus replay grid exceeds its memory budget. Split the measurement or increase max_bytes.")
    field = meta["field"]
    xy,_,_,_ = _xy(xp,radius,na,shift,field)
    energies = tuple(dict.fromkeys(meta["energies"]))
    planes = np.asarray(meta["planes"]).reshape(-1,3)
    spec = meta["annuli"]
    dr = 2*np.pi*weight*radius/na
    data = []
    geometry_error = 0.
    for row,energy_index in enumerate(indices):
        k = 2*np.pi*energies[energy_index]/HC_EV_NM
        zq = _signed_q(xp,xy,radius,k).reshape(-1,3)
        moments = aperture_moments(radius,k,field,planes,spec["wedge_deg"],spec["wedge_azimuth_deg"])
        if areas is not None:
            geometry_error = max(geometry_error,_area_error((dr*na) @ moments[:,:,0],areas[row]))
        moments = xp.asarray(moments)
        terms = [_interpolate(xp,pairs[energy_index][0],nr,na,shift,coordinates=coordinates)]
        if check:
            terms.append(_interpolate(xp,pairs[energy_index][1],nr,na,shift,coordinates=coordinates))
        stats["interpolation_ffts"] += len(terms)
        channels = []
        for term in terms:
            orbits = xp.einsum("rab,rsb->ras",term,moments)
            accepted = term*moments[:,None,0,:1]
            joint = xp.concatenate((orbits,accepted),axis=2)*xp.asarray(dr)[:,None,None]
            channels.append(joint.reshape(-1,6))
        data.append((zq,xp.concatenate(channels,axis=1)))
        del terms,term,channels,joint,accepted,orbits,zq
    total = xp.zeros((len(factors),len(indices),stride),dtype=xp.float64)
    planar,depth = [],[]
    for i,factor in enumerate(factors):
        (planar if len(indices)>1 and _planar(factor) else depth).append(i)
    tasks = []
    if planar:
        xy_flat = xy.reshape(-1,2)
        q = xp.concatenate((xy_flat,xp.zeros((len(xy_flat),1))),axis=1)
        projected = xp.concatenate([proj for _,proj in data],axis=1)
        tasks.append((xp.asarray(planar),slice(None),q,projected,len(indices),
                      _position_plan(xp,[factors[i] for i in planar])))
    if depth:
        ids = xp.asarray(depth)
        plan = _position_plan(xp,[factors[i] for i in depth])
        tasks.extend((ids,slice(i,i+1),q,proj,1,plan) for i,(q,proj) in enumerate(data))
    remaining = meta.get("max_bytes",256*2**20)-dense_bytes
    per_node = max(plan[3] for _,_,_,_,_,plan in tasks)
    if remaining < per_node:
        raise ValueError("Annulus replay has no room for a positional tile. Increase max_bytes or split the measurement.")
    # Keep the NumPy lattice batches cache-sized as the number of factors grows.
    if xp is np:
        remaining = min(remaining,max(per_node,_CPU_POSITION_CACHE_BYTES))
    tile = min(_MAX_POSITION_TILE,remaining//per_node)
    stats["largest_position_tile"] = max(stats["largest_position_tile"],min(tile,nr*na))
    for first in range(0,nr*na,tile):
        last = min(nr*na,first+tile)
        sl = slice(first,last)
        for ids,group,q,proj,count,plan in tasks:
            contribution = _accumulate_tile(xp,plan,q[sl],proj[sl],stats)
            evaluations = (last-first)*len(ids)
            stats["position_node_evaluations"] += evaluations
            stats["avoided_position_node_evaluations"] += evaluations*(count-1)
            stats["committed_tiles"] += 1
            total[ids,group] += contribution.reshape(len(ids),count,stride)
    result = _to_host(xp,total)
    stats["last_aperture_area_error"] = geometry_error
    if xp is not np:
        stats["device_to_host_transfers"] += 1
        stats["device_to_host_bytes"] += result.nbytes
    return result


def _replay_stats():
    return dict(position_node_evaluations=0,interpolation_ffts=0,positional_retries=0,
                avoided_position_node_evaluations=0,committed_tiles=0,device_to_host_transfers=0,
                device_to_host_bytes=0,radial_table_node_evaluations=0,largest_position_tile=0,
                host_to_device_bank_bytes=0,host_to_device_bank_transfers=0,refinements=[])


def _table_edges(table,lo,hi,k):
    knots = np.asarray(table["q_nm_inv"])
    if table["radial"] == "q":
        knots = knots[knots<np.sqrt(2)*k]
        knots = knots*np.sqrt(1-(knots/(2*k))**2)
    return np.r_[lo,knots[(lo<knots)&(knots<hi)],hi]


def _table_mass(meta,table,rows,lo,hi,k,intervals,n,stats):
    nodes,weights = _gauss(n)
    planes = np.asarray(meta["planes"]).reshape(-1,3)
    spec = meta["annuli"]
    batch = max(1,min(512,meta["max_bytes"]//(n*(32*len(rows)+512))))
    result,correction = np.zeros(6),np.zeros(6)
    sampled_area = np.zeros(3)
    for begin in range(0,len(intervals),batch):
        a,b = intervals[begin:begin+batch].T
        half = (b-a)/2
        rho = ((a+half)[:,None]+half[:,None]*nodes).ravel()
        r = (rho-(hi+lo)/2)*(2/(hi-lo))
        h = _radial_at(len(rows),r) @ rows
        s = np.interp(_table_argument(rho,k,table["radial"]),table["q_nm_inv"],
                      table["values"],left=1.,right=1.)
        moments = aperture_moments(rho,k,meta["field"],planes,spec["wedge_deg"],spec["wedge_azimuth_deg"])
        power = np.einsum("rb,rsb->rs",h,moments)
        terms = np.column_stack((power,h*moments[:,0,:1]))
        dr = 2*np.pi*rho*(half[:,None]*weights).ravel()
        sampled_area += dr @ moments[:,:,0]
        weighted = (dr*s) @ terms
        adjusted = weighted-correction
        updated = result+adjusted
        correction = (updated-result)-adjusted
        result = updated
        stats["radial_table_node_evaluations"] += len(rho)
    return result,sampled_area


def _resolve_table(meta,factor,j,pairs,stats):
    table = dict(factor.parameters)
    lo = meta["annuli"]["rho_edges_nm_inv"][j][0]
    mass,uncertainty = np.zeros((len(pairs),6)),np.zeros((len(pairs),2))
    for i,e in enumerate(dict.fromkeys(meta["energies"])):
        hi = meta["stops"][i][j]
        area = np.asarray(meta["area"][i][j])
        if hi <= lo or area[0] <= 0.:
            continue
        k = 2*np.pi*e/HC_EV_NM
        intervals = []
        for first,last in _geometry_intervals(meta,lo,hi,k):
            edges = _table_edges(table,first,last,k)
            intervals.extend(zip(edges[:-1],edges[1:],strict=True))
        intervals = np.asarray(intervals).reshape(-1,2)
        rows,coarse = (bank.mean(axis=1) for bank in pairs[i])
        n = max(6,(len(rows)+3)//2)
        previous = None
        accepted = []
        while n <= _MAX_RADIAL:
            value,sampled_area = _table_mass(meta,table,rows,lo,hi,k,intervals,n,stats)
            area_error = _area_error(sampled_area,area)
            event = dict(annulus=j,energies=[i],radial=n,table_intervals=len(intervals),
                         aperture_area_error=area_error)
            stats["refinements"].append(event)
            if previous is not None:
                p,a = _finite_compare(previous,value,area)
                event.update(relative_power_drift=p,absolute_A_drift=a)
                accepted = [*accepted,(p,a)] if p <= .005 and a <= .002 and area_error <= _AREA_TOLERANCE else []
                if len(accepted) == 2:
                    check,_ = _table_mass(meta,table,coarse,lo,hi,k,intervals,n,stats)
                    op,oa = _finite_compare(value,check,area)
                    event.update(optical_relative_power_drift=op,optical_absolute_A_drift=oa)
                    if op > .005 or oa > .002:
                        raise ValueError("The saved optical annulus bank does not resolve this table. "
                                         "Prepare a more finely partitioned transverse measurement.")
                    mass[i] = value
                    uncertainty[i] = np.max([*accepted,(op,oa)],axis=0)
                    break
            previous = value
            n = math.ceil(1.4*n)+1
        else:
            raise ValueError(f"The radial table quadrature did not converge for annulus {j}.")
    return mass,uncertainty


def _resolve_packing(xp,meta,factors,j,pairs,stats):
    spec = meta["annuli"]
    lo = spec["rho_edges_nm_inv"][j][0]
    nz = len(pairs)
    arrays = np.zeros((len(factors),nz,6))
    uncertainty = np.zeros((len(factors),nz,2))
    groups = {}
    for i,energy in enumerate(dict.fromkeys(meta["energies"])):
        hi = meta["stops"][i][j]
        if lo < hi and meta["area"][i][j][0] > 0.:
            intervals = None
            if meta["planes"]:
                intervals = _geometry_intervals(meta,lo,hi,2*np.pi*energy/HC_EV_NM)
                if not intervals:
                    raise ValueError(f"Calibrated annulus {j} has positive area without resolved radial support.")
            groups.setdefault((hi,intervals),[]).append(i)
    for (hi,intervals),indices in groups.items():
        selected = [pairs[i] for i in indices]
        local_pairs = pairs
        if xp is not np:
            local_pairs = list(pairs)
            for i in indices:
                local_pairs[i] = tuple(xp.asarray(bank) for bank in pairs[i])
                stats["host_to_device_bank_bytes"] += sum(bank.nbytes for bank in pairs[i])
                stats["host_to_device_bank_transfers"] += len(pairs[i])
        nr,na = _grid(selected,factors,lo,hi)
        area = np.asarray(meta["area"])[indices,j]
        previous = None
        passed = 0
        for level in range(9):
            if (nr > _MAX_RADIAL or na > _MAX_ANGLE
                    or nr*na*(len(intervals) if intervals else 1)*(240*len(indices)+288) >= meta["max_bytes"]):
                break
            result = _replay_grid(xp,meta,factors,indices,local_pairs,lo,hi,nr,na,.5*(level%2),stats,
                                  check=passed>=1,intervals=intervals,areas=area)
            fine = result[...,:6]
            area_error = stats["last_aperture_area_error"]
            event = dict(annulus=j, energies=list(indices), radial=nr, azimuth=na, half_step=bool(level%2),
                         aperture_area_error=area_error)
            stats["refinements"].append(event)
            if previous is not None:
                p,a = _finite_compare(previous,fine,area)
                event.update(relative_power_drift=p,absolute_A_drift=a)
                passed = passed+1 if p <= .005 and a <= .002 and area_error <= _AREA_TOLERANCE else 0
                if passed >= 2:
                    op,oa = _finite_compare(fine,result[...,6:],area)
                    event.update(optical_relative_power_drift=op,optical_absolute_A_drift=oa)
                    if op > .005 or oa > .002:
                        raise ValueError("The saved optical annulus bank does not resolve this packing. "
                                         "Prepare a more finely partitioned transverse measurement.")
                    arrays[:,indices] = fine
                    uncertainty[:,indices] = (max(p,prior[0],op),max(a,prior[1],oa))
                    break
                prior = p,a
            previous = fine
            nr = min(_MAX_RADIAL+1,math.ceil(1.35*nr)+1)
            na = 4*math.ceil(1.6*na/4)
        if passed < 2:
            raise ValueError(f"Packing quadrature did not converge for annulus {j} in the available work and "
                             "memory budget. Increase max_bytes or request narrower transverse annuli.")
    return arrays,uncertainty


def _results(meta,factors,blocks,xp,preparation,*,retained_bytes=0,source_bytes=0):
    _preflight_factors(meta,factors)
    stats = _replay_stats()
    unique = tuple(dict.fromkeys(meta["energies"]))
    idx = [unique.index(e) for e in meta["energies"]]
    bounds = np.asarray(meta["annuli"]["rho_edges_nm_inv"])
    area = np.asarray(meta["area"])[idx]
    requested = np.asarray(meta["requested_area"])[idx]
    instrument = np.asarray(meta["instrument_area"])[idx]
    shape = (len(factors),len(unique),len(bounds))
    remaining = meta["max_bytes"]-retained_bytes-source_bytes-64*math.prod(shape)
    if remaining <= 0:
        raise ValueError("The annulus budget cannot hold the response and reduced outputs. Split the factor sweep.")
    combined = np.zeros((*shape,6))
    uncertainty = np.zeros((*shape,2))
    table_ids = [i for i,factor in enumerate(factors) if factor.kind == "table"]
    packing_ids = [i for i,factor in enumerate(factors) if factor.kind != "table"]
    packings = [factors[i] for i in packing_ids]
    # Keep only the reduced outputs and the currently yielded source block.
    for j,pairs in blocks:
        block_bytes = sum(bank.nbytes for pair in pairs for bank in pair)
        # A streamed block adds host storage. CUDA replay separately uploads
        # its current optical block while the basis and reduced outputs live.
        allowance = remaining
        if not retained_bytes:
            allowance -= block_bytes
        if xp is not np and packings:
            allowance -= block_bytes
        if allowance <= 0:
            raise ValueError("The annulus budget cannot hold one optical block with replay scratch.")
        work_meta = dict(meta,max_bytes=allowance)
        if packings:
            combined[packing_ids,:,j],uncertainty[packing_ids,:,j] = _resolve_packing(
                xp,work_meta,packings,j,pairs,stats,
            )
        for i in table_ids:
            combined[i,:,j],uncertainty[i,:,j] = _resolve_table(work_meta,factors[i],j,pairs,stats)
        del pairs
    coverage = np.clip(np.divide(area,requested,out=np.full_like(area,np.nan),where=requested>0.),0.,1.)
    dims = ("energy","annulus")
    channels = (*dims,"aperture")
    radial = meta["origin"] == "radial_profile_center"
    integral_scale = 1. if radial else meta["pitch_nm"]**6
    source_attrs = dict(source_origin=meta["origin"],case_id=meta["case_id"]) if radial else {}
    for factor,group,err in zip(factors,combined[:,idx],uncertainty[:,idx],strict=True):
        mass = group[...,:3]
        mean = np.divide(mass,area,out=np.full_like(mass,np.nan),where=area>0.)
        fields = {label:(dims,mean[...,n]) for n,label in enumerate(("I","I_para","I_perp"))}
        fields.update(A=(dims,_anisotropy(mass,area)), integral=(channels,mass*integral_scale),
                      support_fraction=(channels,coverage.copy()), transverse_area_nm_inv2=(channels,area.copy()),
                      requested_area_nm_inv2=(channels,requested.copy()),
                      instrument_area_nm_inv2=(channels,instrument.copy()),
                      H=( (*dims,"harmonic"),np.divide(group[...,3:],area[:,:,:1],
                         out=np.full_like(group[...,3:],np.nan),where=area[:,:,:1]>0.)),
                      relative_power_drift=(dims,err[...,0]),absolute_A_drift=(dims,err[...,1]))
        yield xr.Dataset(fields,coords=dict(energy=list(meta["energies"]),annulus=np.arange(len(bounds)),
                    rho_lower=("annulus",bounds[:,0].copy()),rho_upper=("annulus",bounds[:,1].copy()),
                    aperture=["all","parallel","perpendicular"],harmonic=["H0","Hc","Hs"]),
                    attrs=dict(host=meta["host"],structure_factor=json_record(factor.record()),
                               normalization="per_site",measurement="transverse_annuli",
                               anisotropy_measure="difference over sum of accepted sector means",
                               integral_units="dimensionless",power_units="nm^2" if radial else "voxel-sum power with k^4",
                               wedge_deg=meta["annuli"]["wedge_deg"],wedge_azimuth_deg=meta["annuli"]["wedge_azimuth_deg"],
                               sampling_counts=deepcopy(stats),preparation=deepcopy(preparation),**source_attrs))


def iter_apply(meta,banks,factors,xp=np):
    if xp is not np:
        meta = dict(meta,max_bytes=min(meta["max_bytes"],xp.cuda.runtime.memGetInfo()[0]//3))
    retained = sum(bank.nbytes for payload in banks for bank in payload.values())
    for first in range(0,len(factors),64):
        group = factors[first:first+64]
        count = len(meta["annuli"]["rho_edges_nm_inv"])
        blocks = ((j,[(b[f"fine_{j}"],b[f"check_{j}"]) for b in banks]) for j in range(count))
        yield from _results(meta,group,blocks,xp,meta["preparation"],retained_bytes=retained)


def validate_banks(meta,banks):
    spec = normalize(meta["annuli"])
    count = len(spec["rho_edges_nm_inv"])
    columns = {f"{kind}_{j}" for kind in ("fine","check") for j in range(count)}
    for bank in banks:
        if set(bank) != columns or any(
            a.ndim != 3 or a.shape[-1] != 3 or a.dtype.kind != "f" or not np.isfinite(a).all()
            or (a.size and (a.shape[0]<2 or a.shape[1]<2)) for a in bank.values()
        ):
            raise ValueError("Invalid saved transverse annulus optical bank.")
    if meta.get("aperture_schema") != 2:
        _recover_geometry(meta)


def stream(morph,host,xp,spec,max_bytes,factors,sink):
    meta = _preflight(morph,host,xp,spec,max_bytes)
    _preflight_factors(meta,factors)
    output_bytes = len(factors)*len(meta["energies"])*len(meta["annuli"]["rho_edges_nm_inv"])*64
    if output_bytes > meta["max_bytes"]//4:
        raise ValueError("The reduced annulus results exceed the memory budget. Split the factor sweep.")
    stats = _diagnostics()
    source = _annular_source_bytes(morph)
    results = _results(meta,factors,_batches(morph,host,xp,meta,stats),xp,stats,source_bytes=source)
    for factor,result in zip(factors,results,strict=True):
        sink(factor,result)
