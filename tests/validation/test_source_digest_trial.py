"""Guard the prepared-response digest byte order across layouts and input changes."""
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from NRSS._structure_response import _morphology_hash


def serial(morph):
    digest = hashlib.sha256(morph._backend_provenance()["nrss_metadata"].encode())
    for _, material in sorted(morph.materials.items()):
        for name in ("Vfrac", "S", "theta", "psi"):
            value = getattr(material, name)
            if isinstance(value, np.ndarray) or hasattr(value, "__cuda_array_interface__"):
                arr = value.get() if hasattr(value, "__cuda_array_interface__") else value
                digest.update(hashlib.sha256(np.ascontiguousarray(arr)).hexdigest().encode())
        if material.Q is not None:
            for name,value in sorted(material.Q.named_arrays().items()):
                digest.update(name.encode())
                digest.update(hashlib.sha256(np.ascontiguousarray(value)).hexdigest().encode())
    return digest.hexdigest()


@pytest.mark.parametrize("contiguous", [True, False])
def test_source_digest_keeps_serial_recipe_and_tracks_changes(contiguous):
    shape = (5, 1024, 512)
    phi = np.full(shape, .38, dtype=np.float32)
    S = np.full(shape, .62, dtype=np.float32)
    if not contiguous:
        phi, S = phi[..., ::-1], S[..., ::-1]
    q = np.full((5, 7, 9), .03, dtype=np.float32)
    active = SimpleNamespace(Vfrac=phi, S=S, theta=None, psi=None, Q=None)
    host = SimpleNamespace(Vfrac=1-phi, S=None, theta=None, psi=None,
                           Q=SimpleNamespace(named_arrays=lambda: {"xz": q, "xy": q*2}))
    meta={"nrss_metadata":"metadata before changes"}
    morph=SimpleNamespace(materials={2:host,1:active},_backend_provenance=lambda:meta)
    def agrees():
        actual = _morphology_hash(morph)
        assert actual == serial(morph)
        return actual
    before=agrees()
    S[0,1,2] += .05
    with_S=agrees()
    assert before != with_S
    q[1,2,3] -= .01
    with_Q=agrees()
    assert with_Q != with_S
    active.Vfrac[3,4,5] -= .01
    host.Vfrac[3,4,5] += .01
    with_phi=agrees()
    assert with_phi != with_Q
    meta["nrss_metadata"]="metadata after optics/geometry changes"
    assert agrees()!=with_phi
