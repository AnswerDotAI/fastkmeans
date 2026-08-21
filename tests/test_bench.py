"""Speed benchmarks for the assignment step. Skipped unless pytest is given --bench.

Run with:
    pytest tests/test_bench.py --bench -s
"""

from __future__ import annotations

import time

import pytest
import torch

from fastkmeans.triton_kernels import triton_kmeans

from .conftest import make_problem, requires_triton, sync

pytestmark = [requires_triton, pytest.mark.bench]

# (n_points, k, d, must_beat_eager) -- n_points is the library's default chunk_size_data.
#
# `must_beat_eager` is only set for d <= 384. Above that the heuristics in
# triton_kernels.py drop to 64x64 tiles with BLOCK_K=16, and the kernel measures
# ~0.5-0.8x of the cuBLAS-backed eager path on an A100-class GPU -- so for large
# embedding dims `use_triton` is currently a slowdown. That predates the
# correctness fix (the old kernel timed the same) and is tracked here rather
# than asserted, so the benchmark reports it instead of failing.
CONFIGS = [
    (51_200, 4_096, 128, True),
    (51_200, 65_536, 128, True),
    (51_200, 4_096, 512, False),
    (51_200, 16_384, 768, False),
]


def _time(fn, device: torch.device, warmup: int = 10, iters: int = 50) -> float:
    """Mean wall time per call, in milliseconds."""
    for _ in range(warmup):  # includes Triton JIT compilation
        fn()
    sync(device)
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    sync(device)
    return (time.perf_counter() - start) / iters * 1e3


def _eager_assign(x, x_norms, c, c_norms, best_ids, chunk_size_centroids=10_240):
    """The non-Triton path from `_kmeans_torch_double_chunked`, for comparison."""
    best_dist = torch.full((x.shape[0],), float("inf"), device=x.device, dtype=x.dtype)
    for c_start in range(0, c.shape[0], chunk_size_centroids):
        c_end = min(c_start + chunk_size_centroids, c.shape[0])
        dist = x_norms.unsqueeze(1) + c_norms[c_start:c_end].unsqueeze(0)
        dist = dist.addmm_(x, c[c_start:c_end].t(), alpha=-2.0, beta=1.0)
        local_min, local_idx = torch.min(dist, dim=1)
        improved = local_min < best_dist
        best_dist[improved] = local_min[improved]
        best_ids[improved] = c_start + local_idx[improved]


@pytest.mark.parametrize("n,k,d,must_beat_eager", CONFIGS, ids=lambda v: str(v))
def test_assignment_throughput(device, n, k, d, must_beat_eager, capsys):
    x, x_norms, c, c_norms, ids = make_problem(n, k, d, device)

    triton_ms = _time(lambda: triton_kmeans(x, x_norms, c, c_norms, ids), device)
    eager_ms = _time(lambda: _eager_assign(x, x_norms, c, c_norms, ids), device)

    # the distance matrix is one n x k x d matmul
    tflops = 2.0 * n * k * d / (triton_ms * 1e-3) / 1e12
    speedup = eager_ms / triton_ms

    with capsys.disabled():
        print(
            f"\n  n={n:,} k={k:,} d={d}: "
            f"triton {triton_ms:7.3f} ms ({tflops:5.1f} TFLOP/s)  "
            f"eager {eager_ms:7.3f} ms  "
            f"speedup {speedup:4.2f}x"
            f"{'' if must_beat_eager else '   (large d: known slower than eager)'}"
        )

    if must_beat_eager:
        assert speedup > 1.0, f"Triton path is {1 / speedup:.2f}x slower than eager at d={d}"


def test_partial_centroid_tile_is_cheap(device, capsys):
    """One extra centroid adds a partial tile; masking it must not cost real time."""
    n, d = 51_200, 128
    timings = {}
    for k in (4_096, 4_097):
        x, x_norms, c, c_norms, ids = make_problem(n, k, d, device)
        timings[k] = _time(lambda: triton_kmeans(x, x_norms, c, c_norms, ids), device)

    ratio = timings[4_097] / timings[4_096]
    with capsys.disabled():
        print(
            f"\n  k=4,096 (aligned) {timings[4_096]:.3f} ms  "
            f"k=4,097 (partial tile) {timings[4_097]:.3f} ms  ratio {ratio:.2f}x"
        )

    assert ratio < 1.3, f"the partial centroid tile costs {ratio:.2f}x the aligned case"
