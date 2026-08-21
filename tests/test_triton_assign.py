"""Correctness of the Triton nearest-centroid assignment kernel.

The kernel tiles the distance matrix over both rows (BLOCK_M) and centroids
(BLOCK_N), so the interesting cases are `k` straddling a BLOCK_N boundary and
`d` straddling a BLOCK_K boundary. Tile sizes come from the heuristics in
`triton_kernels.py`: BLOCK_N is 128 for d <= 384 and 64 above it, BLOCK_K is
16 for d <= 32 or d > 384 and 32 in between.
"""

from __future__ import annotations

import pytest
import torch

from fastkmeans.triton_kernels import triton_kmeans

from .conftest import make_problem, reference_assignment, requires_triton, sync

# k values around and across BLOCK_N (=128 at d=128) boundaries
K_VALUES = [1, 17, 127, 128, 129, 200, 255, 256, 257, 1000, 1023, 4096]

# d values that are and aren't multiples of BLOCK_K, on both sides of the
# d <= 384 heuristic switch
D_VALUES = [8, 32, 33, 50, 96, 100, 128, 384, 385, 400, 512]

# Relative slack on the chosen centroid's distance. Measured worst case across
# these configs is ~4e-4 of the distance spread (pure fp16 rounding on near
# ties); the historical index race showed up as ~2e-1, so this is a wide margin
# that still fails loudly on a regression.
REL_TOL = 5e-3


def _check_optimal(ids, x, c, *, min_agreement=0.99):
    k = c.shape[0]
    assert ids.min().item() >= 0, "negative centroid id"
    assert ids.max().item() < k, f"centroid id {ids.max().item()} out of bounds for k={k}"

    min_dist, min_idx, dist = reference_assignment(x, c)
    chosen = dist.gather(1, ids[:, None]).squeeze(1)
    excess = chosen - min_dist
    spread = (dist.max(dim=1).values - min_dist).mean().clamp_min(1e-6)

    rel = (excess.max() / spread).item()
    assert rel < REL_TOL, f"chosen centroid is {rel:.2e} of the distance spread worse than optimal"

    agreement = (ids == min_idx).float().mean().item()
    assert agreement >= min_agreement, f"only {agreement:.4f} of labels match the fp32 reference"
    return agreement


@requires_triton
@pytest.mark.parametrize("k", K_VALUES)
def test_assignment_matches_fp32_reference(device, k):
    """Labels must be the true nearest centroid, for every k -- including k % BLOCK_N != 0.

    Regression for two bugs: padding lanes of a partial centroid tile winning
    the arg-min (produced ids >= k), and the non-atomic best_idx update racing
    across centroid tiles (produced valid-but-wrong ids for most rows).
    """
    x, x_norms, c, c_norms, ids = make_problem(4096, k, 128, device)
    triton_kmeans(x, x_norms, c, c_norms, ids)
    _check_optimal(ids, x, c)


@requires_triton
@pytest.mark.parametrize("d", D_VALUES)
def test_assignment_across_feature_dims(device, d):
    """d need not be a multiple of BLOCK_K; the K-loop must mask its tail."""
    x, x_norms, c, c_norms, ids = make_problem(2048, 257, d, device)
    triton_kmeans(x, x_norms, c, c_norms, ids)
    _check_optimal(ids, x, c)


@requires_triton
@pytest.mark.parametrize("k", [129, 257, 1023])
def test_ids_are_in_bounds_for_index_add(device, k):
    """The exact failure the kernel used to trigger: a device-side assert in index_add_.

    An out-of-range id only surfaces asynchronously, so exercise the real
    consumer from `_kmeans_torch_double_chunked` rather than just checking max().
    """
    n, d = 4096, 128
    x, x_norms, c, c_norms, ids = make_problem(n, k, d, device)
    triton_kmeans(x, x_norms, c, c_norms, ids)

    cluster_sums = torch.zeros((k, d), device=device, dtype=torch.float32)
    cluster_counts = torch.zeros((k,), device=device, dtype=torch.float32)
    cluster_sums.index_add_(0, ids, x.float())
    cluster_counts.index_add_(0, ids, torch.ones_like(ids, dtype=torch.float32))
    sync(device)

    assert cluster_counts.sum().item() == n


@requires_triton
@pytest.mark.parametrize("k", [129, 1023])
def test_assignment_is_deterministic(device, k):
    """Repeated launches must agree exactly.

    Centroid tiles compete through one atomic on a packed (distance, id) key, so
    the winner does not depend on which tile lands first. The old two-step
    reduction was launch-order dependent.
    """
    x, x_norms, c, c_norms, ids = make_problem(4096, k, 128, device)
    triton_kmeans(x, x_norms, c, c_norms, ids)
    first = ids.clone()
    for _ in range(8):
        ids.zero_()
        triton_kmeans(x, x_norms, c, c_norms, ids)
        assert torch.equal(ids, first), "assignment varies between identical launches"


@requires_triton
def test_ties_resolve_to_lowest_id(device):
    """With duplicate centroids the lowest id wins, regardless of tile order."""
    d, reps = 128, 4
    base = torch.nn.functional.normalize(torch.randn(300, d, generator=torch.Generator().manual_seed(1)), dim=1)
    # each centroid repeated `reps` times, spread across different BLOCK_N tiles
    c = base.repeat(reps, 1).to(device=device, dtype=torch.float16)
    x = base[:64].to(device=device, dtype=torch.float16)
    x_norms = (x.float() ** 2).sum(1).to(torch.float16)
    c_norms = (c.float() ** 2).sum(1).to(torch.float16)
    ids = torch.zeros(x.shape[0], dtype=torch.int64, device=device)

    triton_kmeans(x, x_norms, c, c_norms, ids)
    expected = torch.arange(x.shape[0], device=device)
    assert torch.equal(ids, expected), "duplicate centroids did not resolve to the lowest id"


@requires_triton
def test_zero_distance_is_not_mistaken_for_padding(device):
    """A point sitting exactly on a centroid must still be assigned to it.

    Its squared distance can round slightly negative in fp16, so the packed key
    has to order negative floats correctly.
    """
    d, k = 128, 129
    _, _, c, c_norms, _ = make_problem(1, k, d, device)
    x = c.clone()  # every point is exactly a centroid
    x_norms = c_norms.clone()
    ids = torch.zeros(k, dtype=torch.int64, device=device)

    triton_kmeans(x, x_norms, c, c_norms, ids)
    min_dist, _, dist = reference_assignment(x, c)
    chosen = dist.gather(1, ids[:, None]).squeeze(1)
    assert torch.allclose(chosen, min_dist, atol=1e-4), "exact-match points were not assigned to their centroid"
