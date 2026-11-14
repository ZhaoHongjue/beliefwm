from __future__ import annotations

import numpy as np

from beliefwm.v6.evaluate import mmd_rows, sliced_wasserstein_rows


def test_distances_know_where_the_prototypes_lie() -> None:
    # prototypes 0 and 1 lie close, prototype 2 lies far from both
    atoms = np.array([[0.0, 0.0], [0.1, 0.0], [3.0, 0.0]])
    goal = np.array([[1.0, 0.0, 0.0]] * 3)
    predicted = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    for rows in (sliced_wasserstein_rows, mmd_rows):
        same, near, far = rows(goal, predicted, atoms)
        assert same == 0.0
        assert 0.0 < near < far


def test_sliced_wasserstein_on_a_line_is_the_distance_moved() -> None:
    atoms = np.array([[0.0], [2.0]])
    out = sliced_wasserstein_rows(np.array([[1.0, 0.0]]), np.array([[0.5, 0.5]]), atoms)
    assert np.allclose(out, 1.0)
