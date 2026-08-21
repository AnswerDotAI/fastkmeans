from __future__ import annotations

import pytest
import torch

from fastkmeans.kmeans import HAS_TRITON


def _accelerator() -> torch.device | None:
    """The device the Triton assignment kernel can actually run on, if any."""
    if torch.cuda.is_available():  # NVIDIA or AMD/ROCm
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return None


requires_triton = pytest.mark.skipif(
    not HAS_TRITON or _accelerator() is None,
    reason="needs Triton and an accelerator",
)


@pytest.fixture(scope="session")
def device() -> torch.device:
    dev = _accelerator()
    if dev is None:
        pytest.skip("no accelerator available")
    return dev


def pytest_addoption(parser):
    parser.addoption(
        "--bench",
        action="store_true",
        default=False,
        help="run the benchmarks in tests/test_bench.py (skipped by default)",
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "bench: speed benchmark, only runs with --bench")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--bench"):
        return
    skip = pytest.mark.skip(reason="benchmark; pass --bench to run")
    for item in items:
        if "bench" in item.keywords:
            item.add_marker(skip)


def sync(device: torch.device) -> None:
    """Wait for queued accelerator work, so async faults surface here."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "xpu":
        torch.xpu.synchronize()


def reference_assignment(x: torch.Tensor, c: torch.Tensor):
    """Exact float32 nearest-centroid assignment, used as ground truth.

    Returns (min_sqdist, argmin, full_distance_matrix), all in float32.
    """
    x32, c32 = x.float(), c.float()
    dist = (x32**2).sum(1)[:, None] + (c32**2).sum(1)[None, :] - 2.0 * (x32 @ c32.T)
    min_dist, min_idx = dist.min(dim=1)
    return min_dist, min_idx, dist


def make_problem(n: int, k: int, d: int, device: torch.device, *, normalize: bool = True, seed: int = 0):
    """A float16 assignment problem shaped like the one `_kmeans_torch_double_chunked` builds.

    Returns (data, data_norms, centroids, centroid_norms, best_ids) with the same
    dtypes and layout the library passes to `triton_kmeans`.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(n, d, generator=gen, dtype=torch.float32)
    c = torch.randn(k, d, generator=gen, dtype=torch.float32)
    if normalize:
        x = torch.nn.functional.normalize(x, dim=1)
        c = torch.nn.functional.normalize(c, dim=1)

    x = x.to(device=device, dtype=torch.float16)
    c = c.to(device=device, dtype=torch.float16)
    # norms are computed in fp32 then cast, matching FastKMeans.train
    x_norms = (x.float() ** 2).sum(1).to(torch.float16)
    c_norms = (c.float() ** 2).sum(1).to(torch.float16)
    best_ids = torch.zeros(n, dtype=torch.int64, device=device)
    return x, x_norms, c, c_norms, best_ids
