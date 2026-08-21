"""End-to-end FastKMeans behaviour, including the Triton/eager backend equivalence."""

from __future__ import annotations

import numpy as np
import pytest

from fastkmeans import FastKMeans

from .conftest import requires_triton


def _blobs(n: int, d: int, k: int, seed: int = 0, spread: float = 0.15) -> np.ndarray:
    """n points drawn around k well-separated centres, so the clustering has a right answer."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(k, d)).astype(np.float32)
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    assign = rng.integers(0, k, size=n)
    return (centres[assign] + spread * rng.normal(size=(n, d)).astype(np.float32)).astype(np.float32), assign


@requires_triton
@pytest.mark.parametrize("k", [100, 128, 129, 257, 1000, 1023])
@pytest.mark.parametrize("d", [33, 96, 128, 400, 512])
def test_fit_predict_labels_are_in_range(k, d):
    """The reported crash path: fit_predict used to hit a device-side assert for k % BLOCK_N != 0."""
    x, _ = _blobs(20_000, d, k)
    km = FastKMeans(d=d, k=k, niter=4, seed=0, use_triton=True)
    labels = km.fit_predict(x)

    assert labels.shape == (x.shape[0],)
    assert labels.min() >= 0 and labels.max() < k
    assert km.centroids.shape == (k, d)
    assert np.isfinite(km.centroids).all()


@requires_triton
@pytest.mark.parametrize("k", [129, 257, 1023])
def test_triton_and_eager_agree_given_the_same_centroids(k):
    """Isolates the assignment step: identical centroids must yield identical labels.

    Comparing full fits instead would only measure k-means trajectory divergence,
    since tiny fp differences push the two runs into different local minima.
    """
    d = 128
    x, _ = _blobs(20_000, d, k)
    triton_km = FastKMeans(d=d, k=k, niter=5, seed=0, use_triton=True).fit(x)

    eager_km = FastKMeans(d=d, k=k, niter=5, seed=0, use_triton=False)
    eager_km.centroids = triton_km.centroids

    agreement = np.mean(triton_km.predict(x) == eager_km.predict(x))
    assert agreement >= 0.999, f"backends disagree on {1 - agreement:.4%} of labels"


@requires_triton
@pytest.mark.parametrize("k", [129, 1023])
def test_recovers_well_separated_blobs(k):
    """A sanity check on cluster quality, which the index race silently destroyed.

    Points drawn tightly around k centres should end up with roughly one cluster
    per centre and an inertia close to the generating noise level.
    """
    d, n = 128, 20_000
    x, _ = _blobs(n, d, k, spread=0.05)
    km = FastKMeans(d=d, k=k, niter=15, seed=0, use_triton=True)
    labels = km.fit_predict(x)

    assert len(np.unique(labels)) >= 0.9 * k, "most clusters should be populated"

    resid = x - km.centroids[labels]
    inertia = float((resid**2).sum(axis=1).mean())
    # noise variance per point is d * spread**2 = 128 * 0.0025 = 0.32
    assert inertia < 0.5, f"mean squared distance to assigned centroid is {inertia:.3f}, expected ~0.32"


@requires_triton
def test_predict_is_stable_across_calls():
    d, k = 128, 1023
    x, _ = _blobs(10_000, d, k)
    km = FastKMeans(d=d, k=k, niter=5, seed=0, use_triton=True).fit(x)
    first = km.predict(x)
    for _ in range(3):
        assert np.array_equal(km.predict(x), first)


@requires_triton
@pytest.mark.parametrize("chunk_size_data", [1024, 51_200])
def test_data_chunking_does_not_change_labels(chunk_size_data):
    """Row tiling across data chunks must not affect the result."""
    d, k = 128, 257
    x, _ = _blobs(8_000, d, k)
    km = FastKMeans(d=d, k=k, niter=5, seed=0, use_triton=True, chunk_size_data=chunk_size_data).fit(x)
    ref = FastKMeans(d=d, k=k, niter=5, seed=0, use_triton=True, chunk_size_data=8_000)
    ref.centroids = km.centroids
    assert np.array_equal(km.predict(x), ref.predict(x))
