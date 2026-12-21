"""Transverse aperture moments for a forward Ewald sphere."""

import math

import numpy as np
from scipy.integrate import quad_vec

from ._detector_geometry import DetectorGeometry, normalize_detector


def detector_planes(beam, options):
    """Half-spaces for directions that intersect the calibrated pixel footprint."""
    if options is None:
        return np.empty((0, 3))
    options = normalize_detector(options)
    if (options["kind"] != "physical" or "shape_yx" not in options
            or options.get("pixel_counts", False)):
        raise ValueError("A transverse aperture needs a calibrated physical detector with shape_yx and no solid-angle counts.")
    detector = DetectorGeometry.build(beam, (1, 1, 1), 1., options)
    center, normal = np.asarray(detector.center_mm), np.asarray(detector.normal)
    depth = center @ normal
    planes = [normal]
    for basis, width, center_px, step in zip((detector.u, detector.v), detector.shape[::-1],
                                             detector.center_px, detector.step_xy, strict=True):
        axis = np.asarray(basis)
        first = axis @ center-(center_px+.5)*step
        last = first+width*step
        planes.extend((depth*axis-first*normal, last*normal-depth*axis))
    return np.asarray(planes)


def aperture_moments(radius, k, field, planes, wedge_deg, azimuth_deg, *, lateral_cap=None):
    """Average 1, cos(2 chi), sin(2 chi) over all and opposite sector apertures."""
    half = math.radians(wedge_deg/2)
    alpha = math.radians(azimuth_deg) % (2*math.pi)
    if not len(planes) and (lateral_cap is None or max(radius,default=0.)<=lateral_cap):
        f = 2*half/math.pi
        c = math.sin(2*half)*math.cos(2*alpha)/math.pi
        s = math.sin(2*half)*math.sin(2*alpha)/math.pi
        return np.broadcast_to(np.array([[1.,0.,0.], [f,c,s], [f,-c,-s]]), (len(radius),3,3))
    e0 = np.asarray(field)
    e1 = np.cross((0., 0., 1.), e0)
    circle = 2*math.pi
    centers = (alpha, alpha+math.pi/2)
    edges = [(a+b+d) % circle for a in centers for b in (0.,math.pi) for d in (-half,half)]
    against_e0, against_e1 = planes @ e0, planes @ e1
    amplitude = np.hypot(against_e0, against_e1)
    angle = np.arctan2(against_e1, against_e0)
    if lateral_cap is not None:
        square = np.array(((1.,0.,0.),(-1.,0.,0.),(0.,1.,0.),(0.,-1.,0.)))
        angle = np.r_[angle,np.arctan2(square @ e1,square @ e0)]
    result = np.zeros((len(radius),3,3))
    for i, rho in enumerate(radius):
        hxy = rho/k
        hz = np.sqrt(max(0.,1-hxy*hxy))
        a = hxy*amplitude
        b = hz*planes[:,2]
        if lateral_cap is not None:
            a = np.r_[a,np.full(4,rho)]
            b = np.r_[b,np.full(4,lateral_cap)]
        crossing = a > abs(b)
        width = np.arccos(-b[crossing]/a[crossing])
        theta = angle[crossing]
        splits = np.unique(np.r_[0.,circle,edges,(theta-width)%circle,(theta+width)%circle])
        left,right = splits[:-1],splits[1:]
        mid = (left+right)/2
        live = np.all(a[:, None]*np.cos(mid-angle[:,None])+b[:,None] >= 0.,axis=0)
        parts = np.column_stack((right-left, .5*(np.sin(2*right)-np.sin(2*left)),
                                .5*(np.cos(2*left)-np.cos(2*right))))/circle
        result[i,0] = parts[live].sum(axis=0)
        for j, origin in enumerate(centers,1):
            sector = np.abs((mid-origin+math.pi/2) % math.pi-math.pi/2) <= half
            result[i,j] = parts[live & sector].sum(axis=0)
    return result


def radial_breaks(lo, hi, k, field, planes, wedge_deg, azimuth_deg):
    """Radii where a panel edge, corner or wedge changes angular support."""
    if hi <= lo:
        return (lo,)
    if not len(planes):
        return (lo,hi)
    normals = planes/np.linalg.norm(planes,axis=1,keepdims=True)
    z = np.array((0.,0.,1.))
    points = [z-p[2]*p for p in normals]
    for i,p in enumerate(normals):
        for other in normals[i+1:]:
            d = np.cross(p,other)
            points.append(d if d[2]>=0. else -d)
    e0 = np.asarray(field)
    e1 = np.cross(z,e0)
    alpha,half = np.radians((azimuth_deg,wedge_deg/2))
    for offset in (0.,np.pi/2,np.pi,3*np.pi/2):
        for a in (alpha+offset-half,alpha+offset+half):
            direction = np.cos(a)*e0+np.sin(a)*e1
            for p in normals:
                along = p @ direction
                if along*p[2] < 0.:
                    points.append(abs(p[2])*direction+abs(along)*z)
    radius = np.linalg.norm(points,axis=1)
    unit = np.asarray(points)[radius>0.]/radius[radius>0.,None]
    accepted = (unit[:,2]>=0.) & np.all(unit @ normals.T >= -32*np.finfo(float).eps,axis=1)
    candidates = k*np.linalg.norm(unit[accepted,:2],axis=1)
    interior = sorted(candidates[(lo<candidates)&(candidates<hi)])
    bounds = [lo]
    tolerance = 32*np.finfo(float).eps*k
    for r in interior:
        if r-bounds[-1]>tolerance and hi-r>tolerance:
            bounds.append(float(r))
    return (*bounds,hi)


def aperture_intervals(lo,hi,k,field,planes,wedge_deg,azimuth_deg):
    """Partition the nonempty radial support, including clipped sector edges."""
    edges = radial_breaks(lo,hi,k,field,planes,wedge_deg,azimuth_deg)
    if len(edges)<2:
        return ()
    limits = np.column_stack((edges[:-1],edges[1:]))
    moments = aperture_moments(limits.mean(1),k,field,planes,wedge_deg,azimuth_deg)
    return tuple(map(tuple,limits[moments[:,0,0]>0.]))


def transverse_area(lo, hi, k, field, planes, wedge_deg, azimuth_deg, *, lateral_cap=None):
    if lateral_cap is not None:
        hi = min(hi,math.sqrt(2)*lateral_cap)
    if hi <= lo:
        return np.zeros(3)
    if not len(planes) and (lateral_cap is None or hi<=lateral_cap):
        return math.pi*(hi-lo)*(hi+lo)*np.array((1.,wedge_deg/180,wedge_deg/180))
    breaks = radial_breaks(lo,hi,k,field,planes,wedge_deg,azimuth_deg)
    points = list(breaks[1:-1])
    if lateral_cap is not None and lo<lateral_cap<hi:
        points.append(lateral_cap)
    value, error = quad_vec(
        lambda r: 2*math.pi*r*aperture_moments([r],k,field,planes,wedge_deg,azimuth_deg,
                                             lateral_cap=lateral_cap)[0,:,0],
        lo,hi,points=points,epsabs=1e-14,epsrel=1e-9,
    )
    if error > 1e-13+1e-6*np.max(value):
        raise ValueError("The calibrated transverse aperture could not be integrated to its geometric tolerance.")
    return value
