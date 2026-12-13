"""Run with bm_cusps on PYTHONPATH from the pinned upstream checkout."""
import numpy as np
from bmsurf import BMSurface
from bmgraph import cycle_and_length_features

surface = BMSurface.random(16, np.random.default_rng(4))
features = cycle_and_length_features(surface, W=10)
assert 2 * surface.g == surface.n + 2 - surface.V
assert sum(surface.k) == 6 * surface.n
assert features['n_geodesics_below_cut'] == 7
print(surface.g, surface.V, features['ell_cut'])
