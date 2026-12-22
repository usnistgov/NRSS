"""Validation and ownership of the radial exchange schema."""

import numpy as np
import pytest

from NRSS.radial import RadialMorphology
from _radial_truth import optics, profile


def test_radial_case_binding_and_zero_copy():
    one = profile(order=-.25)
    data = {
        **one,
        "case_ids": ("inner", "outer"),
        "r_nm": np.stack((one["r_nm"], one["r_nm"] + 1)),
        **{key: np.repeat(one[key], 2, axis=0) for key in ("phi", "core_phi", "exterior_phi", "Qrr")},
    }
    radial = RadialMorphology.from_radial_v1(data)
    assert radial.case_ids == data["case_ids"]
    case = radial.case("outer")
    for name in ("r_nm", "phi", "Qrr", "core_phi", "exterior_phi"):
        assert radial.to_radial_v1()[name] is data[name]
        assert np.shares_memory(case.to_radial_v1()[name], data[name])
    assert case.to_radial_v1()["r_nm"][0, 0] == one["r_nm"][0] + 1
    with pytest.raises(ValueError, match="Unknown radial case"):
        radial.case("missing")
    copied = RadialMorphology.from_radial_v1(data, copy=True)
    assert not np.shares_memory(copied.to_radial_v1()["phi"], data["phi"])
    assert copied._copy_bytes == sum(data[key].nbytes for key in ("r_nm", "phi", "Qrr", "core_phi", "exterior_phi"))
    radial.bind_optics(optics())


@pytest.mark.parametrize(("patch", "message"), [
    ({"schema": "unknown"}, "schema"),
    ({"radius_units": "um"}, "nanometres"),
    ({"density_mode": "relative_density"}, "linear"),
    ({"r_nm": np.array([16., 11.])}, "increasing"),
    ({"r_nm": np.array([0., 16.])}, "origin"),
    ({"core_phi": np.array([[.9, .1, .1]])}, "closure"),
    ({"exterior_phi": np.array([[1.1, -.1, 0.]])}, "density"),
    ({"M": np.empty(0)}, "supplied together"),
])
def test_radial_rejects_invalid_exchange(patch, message):
    with pytest.raises(ValueError, match=message):
        RadialMorphology.from_radial_v1({**profile(order=-.25), **patch})


def test_radial_moments_shape_and_near_zero_support():
    data = profile(order=-.25)
    data["M"] = np.ones_like(data["phi"])
    data["Grr"] = data["M"] * data["Qrr"]
    RadialMorphology.from_radial_v1(data)
    data["M"][tuple(np.argwhere(data["Qrr"] != 0)[0])] = 0.
    with pytest.raises(ValueError, match="Grr/M"):
        RadialMorphology.from_radial_v1(data)


@pytest.mark.gpu
def test_radial_consumer_stream_and_producer_lifetime():
    import cupy as cp

    class Producer:
        def __init__(self):
            self.stream = cp.cuda.Stream(non_blocking=True)
            with self.stream:
                self.mapping = {key: cp.asarray(value) if isinstance(value, np.ndarray) else value
                                for key, value in profile(order=-.25).items()}
                self.completion = self.stream.record()

        def to_radial_v1(self):
            return self.mapping

        def wait_on(self, stream):
            stream.wait_event(self.completion)

    consumer = cp.cuda.Stream(non_blocking=True)
    producer = Producer()
    radial = RadialMorphology.from_radial_v1(producer, optics=optics(), stream=consumer, copy=False)
    assert radial.to_radial_v1()["phi"] is producer.mapping["phi"]
    del producer
    other = cp.cuda.Stream(non_blocking=True)
    with other:
        radial.wait_on(other)
        np.testing.assert_array_equal(radial.to_radial_v1()["phi"].get(), profile(order=-.25)["phi"])
    with pytest.raises(ValueError, match="namespace or CUDA device"):
        RadialMorphology.from_radial_v1(dict(radial.to_radial_v1(), r_nm=profile()["r_nm"]))
