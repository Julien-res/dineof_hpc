"""Cross-validation hold-out: isolated points drawn like DINEOF GHER (the 2D patch hold-out was removed)."""
import warnings

import numpy as np
import pytest

from dineof_hpc.core.main import dineof, select_cv_points
from test_oi_error import _synthetic


def test_points_are_observed_disjoint_and_reproducible():
    X, mask, t = _synthetic(seed=1)
    groups = select_cv_points(X, 300, mask_2d=mask, seed=5)
    again = select_cv_points(X, 300, mask_2d=mask, seed=5)
    rows = np.concatenate([g[0] for g in groups]); cols = np.concatenate([g[1] for g in groups])
    assert len(rows) == 300
    assert np.isfinite(X[rows, cols]).all()                        # only observed values are withheld
    assert len(set(zip(rows.tolist(), cols.tolist()))) == len(rows)  # no point is drawn twice
    for (r1, c1), (r2, c2) in zip(groups, again):
        np.testing.assert_array_equal(r1, r2); np.testing.assert_array_equal(c1, c2)


def test_points_without_mask():
    X = np.random.default_rng(0).normal(size=(200, 30)).astype(np.float32)
    X[X > 1.0] = np.nan
    rows, cols = [np.concatenate(z) for z in zip(*select_cv_points(X, 90, seed=2))]
    assert np.isfinite(X[rows, cols]).all() and len(rows) == 90


def test_points_are_isolated_not_blocks():
    X, mask, t = _synthetic(seed=3)
    rows, cols = [np.concatenate(z) for z in zip(*select_cv_points(X, 200, mask_2d=mask, seed=1))]
    same_date = {}
    for r, c in zip(rows.tolist(), cols.tolist()):
        same_date.setdefault(c, []).append(r)
    assert max(len(v) for v in same_date.values()) < 20           # spread over the dates, not 121-pixel blocks on one date


def test_patch_parameters_are_deprecated_and_ignored():
    X, mask, t = _synthetic(seed=2)
    kw = dict(data=X, time_coords=t, mask=mask, apply_log=False, use_climatology=False, nev=6, cv_ratio=0.05, seed=3, verbose=False)
    _, m0 = dineof(**kw)
    with pytest.warns(DeprecationWarning):
        _, m1 = dineof(cv_patch_size=11, n_cv_runs=3, **kw)
    np.testing.assert_array_equal(m0["cv_rows"], m1["cv_rows"])    # same points whatever the old patch settings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dineof(**kw)                                              # no warning with the defaults


def _cloud_points(X, n, seed=1, n_clean=None):
    groups = select_cv_points(X, n, seed=seed, cloud_masks=True, n_clean=n_clean)
    return [np.concatenate(z) for z in zip(*groups)]


def test_cloud_points_follow_dineof_cvp():
    X, mask, t = _synthetic(seed=1)
    obs = np.isfinite(X)
    n_obs = obs.sum(axis=0)
    rows, cols = _cloud_points(X, 300, n_clean=5)
    r2, c2 = _cloud_points(X, 300, n_clean=5)
    np.testing.assert_array_equal(rows, r2); np.testing.assert_array_equal(cols, c2)
    assert obs[rows, cols].all()                                           # only observed values are withheld
    assert len(set(zip(rows.tolist(), cols.tolist()))) == len(rows)
    clean = set(np.argsort(X.shape[0] - n_obs, kind="stable")[:5].tolist())
    assert set(np.unique(cols).tolist()) <= clean                          # only the 5 cleanest dates are used
    for c in np.unique(cols):
        pts = rows[cols == c]
        donors = [d for d in range(X.shape[1]) if d not in clean and not obs[pts, d].any()]
        assert donors                                                      # a non-clean donor is missing on every withheld pixel
        # complete cloud: every pixel observed at c and missing at that donor is withheld, none is thinned
        assert any(((obs[:, c] & ~obs[:, d]).sum() == len(pts)) for d in donors)


def test_cloud_points_auto_nclean_reaches_target_and_validates():
    X, mask, t = _synthetic(seed=1)
    rows, cols = _cloud_points(X, 400)
    assert len(rows) >= 100 and len(np.unique(cols)) >= 1
    with pytest.raises(ValueError):
        select_cv_points(X, 10, cloud_masks=True, n_clean=X.shape[1])


def test_default_is_isolated_points_and_unchanged_by_the_new_option():
    X, mask, t = _synthetic(seed=2)
    kw = dict(data=X, time_coords=t, mask=mask, apply_log=False, use_climatology=False, nev=6, cv_ratio=0.05, seed=3, verbose=False)
    a, m0 = dineof(**kw)
    b, m1 = dineof(cv_cloud_masks=False, **kw)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(m0["cv_rows"], m1["cv_rows"]); np.testing.assert_array_equal(m0["cv_cols"], m1["cv_cols"])
    for (r1, c1), (r2, c2) in zip(select_cv_points(X, 100, mask_2d=mask, seed=4), select_cv_points(X, 100, mask_2d=mask, seed=4, cloud_masks=False)):
        np.testing.assert_array_equal(r1, r2); np.testing.assert_array_equal(c1, c2)


def test_cv_cloud_masks_runs_end_to_end():
    X, mask, t = _synthetic(seed=2)
    kw = dict(data=X, time_coords=t, mask=mask, apply_log=False, use_climatology=False, nev=6, cv_ratio=0.05, seed=3, verbose=False)
    _, m0 = dineof(**kw)
    _, m1 = dineof(cv_cloud_masks=True, **kw)
    assert len(m1["cv_rows"]) > 0 and np.isfinite(m1["cv_truth"]).all() and np.isfinite(m1["cv_pred"]).all()
    assert not np.array_equal(m0["cv_cols"], m1["cv_cols"])


def _cube(X, mask, land):
    cube = np.full((X.shape[1],) + mask.shape, land, dtype=np.float32)
    for k in range(X.shape[1]):
        cube[k][mask] = X[:, k]
    return cube


def test_cloud_cv_uses_only_water_pixels_of_the_mask():
    X, mask, t = _synthetic(seed=2)
    kw = dict(time_coords=t, mask=mask, apply_log=False, use_climatology=False, nev=6, cv_ratio=0.05, seed=3,
              verbose=False, cv_cloud_masks=True, cv_cloud_nclean=4)
    _, m_nan = dineof(data=_cube(X, mask, np.nan), **kw)           # land = NaN
    _, m_junk = dineof(data=_cube(X, mask, 123.0), **kw)           # land = finite junk, must be ignored through the mask
    for key in ("cv_rows", "cv_cols"):
        np.testing.assert_array_equal(m_nan[key], m_junk[key])
    wy, wx = np.where(mask)                                       # rows of X are the water pixels (mask True = water)
    assert mask[wy[m_nan["cv_rows"]], wx[m_nan["cv_rows"]]].all()
    cube = _cube(X, mask, np.nan)
    assert np.isfinite(cube[m_nan["cv_cols"], wy[m_nan["cv_rows"]], wx[m_nan["cv_rows"]]]).all()
    # the clean dates are ranked on water pixels only: land NaN does not change which dates are the cleanest
    assert set(np.unique(m_nan["cv_cols"]).tolist()) <= set(np.argsort(np.isnan(X).sum(axis=0), kind="stable")[:4].tolist())
