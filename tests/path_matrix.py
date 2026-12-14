from __future__ import annotations

from dataclasses import dataclass
import os

from NRSS.backends.registry import warn_redirect


@dataclass(frozen=True)
class ComputationPath:
    id: str
    backend: str
    backend_options: dict[str, object]
    category: str
    supports_cli: bool
    supports_reference_parity: bool
    resident_mode: str | None = None
    field_namespace: str = "numpy"
    ownership_policy: str | None = None


PEER_PATHS: tuple[ComputationPath, ...] = (
    ComputationPath(
        id="cupy_tensor_coeff",
        backend="cupy-rsoxs",
        backend_options={"execution_path": "tensor_coeff"},
        category="cupy",
        supports_cli=False,
        supports_reference_parity=True,
        resident_mode="device",
        field_namespace="cupy",
        ownership_policy="borrow",
    ),

)

PATHS_BY_ID = {path.id: path for path in PEER_PATHS}
DEFAULT_PATH_IDS = ("cupy_tensor_coeff",)
SPEED_VARIANT_ENV = "NRSS_TEST_SPEED_VARIANT"
SPEED_VARIANTS = ("compact_c2c", "compact_r2c")


def get_computation_path(path_id: str) -> ComputationPath:
    if path_id in {"legacy_cyrsoxs", "cupy_direct_polarization"}:
        warn_redirect("test path", repr(path_id), "'cupy_tensor_coeff'")
        path_id = "cupy_tensor_coeff"
    try:
        path = PATHS_BY_ID[path_id]
    except KeyError as exc:
        known = ", ".join(PATHS_BY_ID)
        raise ValueError(f"Unknown NRSS computation path {path_id!r}. Known paths: {known}.") from exc
    if os.environ.get(SPEED_VARIANT_ENV) == "compact_c2c":
        warn_redirect("test speed variant", "'compact_c2c'", "'compact_r2c'")
    return path


def peer_paths_for_backend(backend: str) -> tuple[ComputationPath, ...]:
    return tuple(get_computation_path(path.id) for path in PEER_PATHS if path.backend == backend)


def default_path_for_backend(backend: str) -> ComputationPath:
    matches = peer_paths_for_backend(backend)
    if not matches:
        raise ValueError(f"No maintained computation path maps to backend {backend!r}.")
    return matches[0]
