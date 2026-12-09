"""Fail when a default diverges or when a parameter of dineof_params.toml is ignored."""

import ast
import inspect
import re
from pathlib import Path

import numpy as np
import pytest

from dineof_hpc.config import load_dine_opts
from dineof_hpc.core import io_utils, main
from dineof_hpc.core.main import dineof

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ("conservative", "fast")
CORE = {k: p.default for k, p in inspect.signature(dineof).parameters.items()}
PIPELINE = {k: p.default for k, p in inspect.signature(io_utils.run_reconstruction_pipeline).parameters.items()}

# The only values of the shipped profiles allowed to differ from the dineof() signature.
INTENTIONAL = {
    "conservative": {"subsample_ratio": 0.1, "debug": True},
    "fast": {"nev": 15, "toliter": 1e-2, "nitemax": 50, "cv_max_points": 50_000,
             "cv_patience": 1, "subsample_ratio": 0.1},
}


@pytest.mark.parametrize("profile", PROFILES)
def test_profile_differs_from_signature_only_where_declared(profile):
    opts = load_dine_opts(profile=profile)
    assert {k: v for k, v in opts.items() if v != CORE[k]} == INTENTIONAL[profile]


def test_core_and_pipeline_defaults_agree():
    differ = {k for k in set(CORE) & set(PIPELINE) if CORE[k] != PIPELINE[k]}
    assert differ == {"apply_log", "use_climatology", "solver"}


def test_internal_helpers_share_core_defaults():
    for func in (main._parallel_AtA, main._estimate_nev, main._randomized_eigh):
        params = inspect.signature(func).parameters
        for key in ("subsample_ratio", "subsample_min", "seed"):
            if key in params:
                assert params[key].default == CORE[key], (func.__name__, key)


def _table_rows(text):
    for line in text.splitlines():
        if line.startswith("| `"):
            yield [c.strip() for c in line.strip().strip("|").split("|")]


def _literals(cell):
    return [ast.literal_eval(v) for v in re.findall(r"`([^`]+)`", cell)]


def test_readme_parameter_tables_match_signatures():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    section = text.split("### Parameters")[1].split("## Recommendations")[0]
    checked = set()
    for cells in _table_rows(section):
        names, scope, default = re.findall(r"`([^`]+)`", cells[0]), cells[1], cells[3]
        if "required" in default:
            continue
        if default.startswith("core "):
            core, pipe = _literals(default)
            assert (CORE[names[0]], PIPELINE[names[0]]) == (core, pipe), names[0]
            checked.add(names[0])
            continue
        values = _literals(default)
        if len(values) == 1:
            values *= len(names)
        for name, value in zip(names, values):
            for sig, applies in ((CORE, scope in ("core", "both")), (PIPELINE, scope in ("pipeline", "both"))):
                if applies:
                    assert sig[name] == value, name
            checked.add(name)
    required = {"data", "input_nc", "mask_file", "var_name", "out_dir"}
    assert (set(CORE) | set(PIPELINE)) - required <= checked


def test_readme_profile_table_matches_toml():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    section = text.split("### Where to set `nev`")[1].split("### Parameters")[0]
    profiles = {p: load_dine_opts(profile=p) for p in PROFILES}
    rows = {}
    for cells in _table_rows(section):
        key = cells[0].strip("`")
        rows[key] = True
        values = [ast.literal_eval(re.findall(r"`([^`]+)`", c)[-1]) for c in cells[1:]]
        assert values == [CORE[key]] + [profiles[p][key] for p in PROFILES], key
    assert set(rows) == set().union(*INTENTIONAL.values())


def test_example_script_literals_match_pipeline_defaults():
    tree = ast.parse((ROOT / "src" / "dineof_hpc" / "example.py").read_text(encoding="utf-8"))
    call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call)
                and getattr(n.func, "id", "") == "run_reconstruction_pipeline")
    assert {k.arg for k in call.keywords} <= set(PIPELINE)
    for kw in call.keywords:
        if isinstance(kw.value, ast.Constant):
            assert kw.value.value == PIPELINE[kw.arg], kw.arg
    jobs = next(n.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", "") == "JOBS")
    for job in jobs.elts:
        for key, value in zip(job.keys, job.values):
            if PIPELINE.get(key.value, inspect.Parameter.empty) is not inspect.Parameter.empty and isinstance(value, ast.Constant):
                assert value.value == PIPELINE[key.value], key.value


def test_parameter_file_is_packaged():
    assert 'dineof_hpc = ["*.toml"]' in (ROOT / "pyproject.toml").read_text(encoding="utf-8")


# --- Every key of the parameter file must act inside dineof(), not only reach it. ---

def _data():
    rng = np.random.default_rng(1)
    X = (rng.standard_normal((300, 4)) @ rng.standard_normal((4, 40))
         + 0.3 * rng.standard_normal((300, 40))).astype(np.float32)
    X[rng.uniform(size=X.shape) < 0.3] = np.nan
    return X


def _run(X=None, **kwargs):
    opts = dict(nev=5, nitemax=4, verbose=False)
    opts.update(kwargs)
    return dineof(_data() if X is None else X, **opts)


def _spy(monkeypatch, name):
    calls = []
    real = getattr(main, name)

    def wrapper(*args, **kwargs):
        calls.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(main, name, wrapper)
    return calls


def _check_filter(monkeypatch, key, index, value):
    calls = _spy(monkeypatch, "_ssvd_spectral")
    _run(**{key: value})
    assert calls and all(args[index] == value for args, _ in calls)


def _check_subsample(monkeypatch):
    calls = _spy(monkeypatch, "_ssvd_spectral")
    _run(subsample_ratio=0.5, subsample_min=100)
    assert all(len(kw["idx_sub"]) == 150 for _, kw in calls)
    calls.clear()
    _run(subsample_ratio=0.5, subsample_min=1000)
    assert all(kw["idx_sub"] is None for _, kw in calls)


def _check_exclude_cv(monkeypatch):
    a = _run(exclude_cv_in_final=True, keep_observations=False)[0]
    b = _run(exclude_cv_in_final=False, keep_observations=False)[0]
    assert not np.allclose(a, b)


def _check_keep_observations(monkeypatch):
    obs = np.isfinite(_data())
    assert np.allclose(_run(keep_observations=True)[0][obs], _data()[obs], atol=1e-5)
    assert not np.allclose(_run(keep_observations=False)[0][obs], _data()[obs], atol=1e-5)


def _check_verbose(monkeypatch, capsys):
    _run(verbose=False)
    assert capsys.readouterr().out == ""
    _run(verbose=True)
    assert capsys.readouterr().out != ""


def _expect(condition):
    assert condition


PROBES = {
    "nev": lambda m: _expect(_run(nev=3)[1]["nev_used"] == 3),
    "toliter": lambda m: _expect(_run(toliter=1e9)[1]["final_iters"] == 1 and _run(toliter=0.0)[1]["final_iters"] == 4),
    "nitemax": lambda m: _expect(_run(toliter=0.0, nitemax=2)[1]["final_iters"] == 2),
    "alpha": lambda m: _check_filter(m, "alpha", 3, 0.123),
    "numit": lambda m: _check_filter(m, "numit", 4, 7),
    "cv_ratio": lambda m: _expect(len(_run(cv_ratio=0.04)[1]["cv_rows"]) > 1.5 * len(_run(cv_ratio=0.02)[1]["cv_rows"])),
    "cv_max_points": lambda m: _expect(len(_run(cv_max_points=60)[1]["cv_rows"]) == 60),
    "cv_patience": lambda m: _expect(len(_run(cv_patience=0)[1]["valc"]) == 2 and len(_run(cv_patience=99)[1]["valc"]) == 5),
    "min_improvement": lambda m: _expect(len(_run(min_improvement=1.0, cv_patience=99)[1]["valc"]) == 2),
    "exclude_cv_in_final": _check_exclude_cv,
    "keep_observations": _check_keep_observations,
    "subsample_ratio": _check_subsample,
    "subsample_min": _check_subsample,
    "seed": lambda m: _expect(not np.array_equal(_run(seed=1)[1]["cv_rows"], _run(seed=2)[1]["cv_rows"])),
    "verbose": _check_verbose,
    "debug": lambda m: _expect(_run(debug=False)[1]["timings"] is None and _run(debug=True)[1]["timings"] is not None),
}


def test_every_toml_key_has_a_probe():
    keys = set().union(*(load_dine_opts(profile=p) for p in PROFILES))
    assert keys <= set(PROBES)


@pytest.mark.parametrize("key", sorted(PROBES))
def test_parameter_acts_inside_dineof(key, monkeypatch, capsys):
    args = (monkeypatch, capsys) if key == "verbose" else (monkeypatch,)
    PROBES[key](*args)


@pytest.mark.parametrize("sigma, expected", [(None, None), (2.0, [2.0]), ([1.0, 3.0], [1.0, 3.0])])
def test_spatial_refinement_sigma_float_list_or_none(sigma, expected, tmp_path, monkeypatch):
    class Stop(Exception):
        pass

    seen = {}

    def fake_gate(**kwargs):
        seen.update(kwargs)
        raise Stop

    X = np.ones((4, 3), dtype=np.float32)
    monkeypatch.setattr(io_utils, "load_netcdf_masked",
                        lambda **kw: (X, np.ones((2, 2), bool), {"time": np.arange(3), "lat": [0, 1], "lon": [0, 1]}))
    monkeypatch.setattr(io_utils, "dineof", lambda **kw: (X.copy(), {"cv_truth": X[0], "cv_pred": X[0]}))
    monkeypatch.setattr(io_utils, "arbitrate_local_residual_refinement", fake_gate)
    with pytest.raises(Stop):
        io_utils.run_reconstruction_pipeline("in.nc", "mask.nc", "v", str(tmp_path),
                                             apply_local_refinement=True, local_refinement_sigma=sigma)
    assert seen["candidate_sigmas"] == expected


@pytest.mark.parametrize("use_climatology", [False, True])
def test_automatic_nev_uses_the_prepared_matrix(use_climatology, monkeypatch):
    X = np.exp(0.3 * _data())
    X[::7, ::5] = -999.0                      # sentinel removed by `threshold`
    seen = {}
    real = main._estimate_nev

    def spy(Xa, *args, **kwargs):
        seen["Xa"] = np.array(Xa)
        return real(Xa, *args, **kwargs)

    monkeypatch.setattr(main, "_estimate_nev", spy)
    meta = _run(nev=None, apply_log=True, use_climatology=use_climatology, threshold=0.0, X=X)[1]

    expected = np.where(X > 0.0, X, np.nan)
    expected = np.log(expected)
    expected -= np.nanmean(expected, axis=1, keepdims=True) if use_climatology else np.nanmean(expected)
    np.testing.assert_allclose(seen["Xa"], expected, atol=1e-5)
    assert meta["nev_used"] == real(expected, expected.shape[1])
