import numpy as np
import pytest

from olynull.diagnostics import ess, rhat

az = pytest.importorskip("arviz")


@pytest.mark.parametrize("phi,shift", [(0.0, 0.0), (0.9, 0.0), (0.99, 0.0), (0.5, 1.0)])
def test_matches_arviz(phi, shift):
    rng = np.random.default_rng(0)
    m, n = 4, 2000
    x = np.zeros((m, n))
    e = rng.normal(size=(m, n))
    for t in range(1, n):
        x[:, t] = phi * x[:, t - 1] + e[:, t]
    x += np.arange(m)[:, None] * shift
    assert rhat(x) == pytest.approx(float(az.rhat(x)), rel=1e-6)
    assert ess(x) == pytest.approx(float(az.ess(x)), rel=0.01)  # ArviZ adds a small end-of-sequence correction
