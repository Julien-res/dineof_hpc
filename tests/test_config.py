import inspect

import numpy as np
import pytest

from dineof_hpc.config import load_dine_opts
from dineof_hpc.core import io_utils
from dineof_hpc.core.main import dineof

PROFILES = ("conservative", "fast")


def test_default_profile_nev_automatic():
    opts = load_dine_opts(profile="conservative")
    assert opts["nev"] is None
    assert opts["alpha"] == 0.01 and opts["cv_patience"] == 3


def test_fast_profile_and_override():
    assert load_dine_opts(profile="fast")["nev"] == 15
    assert load_dine_opts(profile="fast", nev=30)["nev"] == 30


def test_custom_file_and_unknown_profile(tmp_path, monkeypatch):
    f = tmp_path / "p.toml"
    f.write_text("[a]\nnev = 12\n")
    monkeypatch.setenv("DINEOF_CONFIG", str(f))
    assert load_dine_opts(profile="a")["nev"] == 12
    with pytest.raises(ValueError):
        load_dine_opts(profile="missing")


@pytest.mark.parametrize("profile", PROFILES)
def test_profile_keys_are_dineof_parameters(profile):
    params = inspect.signature(dineof).parameters
    opts = load_dine_opts(profile=profile)
    assert set(opts) <= set(params)
    for key in ("alpha", "numit", "cv_ratio", "min_improvement", "exclude_cv_in_final",
                "keep_observations", "subsample_min", "seed"):
        assert opts[key] == params[key].default, key


@pytest.mark.parametrize("profile", PROFILES)
def test_toml_values_reach_dineof_through_pipeline(profile, tmp_path, monkeypatch):
    class Stop(Exception):
        pass

    seen = {}

    def fake_dineof(**kwargs):
        seen.update(kwargs)
        raise Stop

    X = np.ones((4, 3), dtype=np.float32)
    monkeypatch.setattr(io_utils, "load_netcdf_masked",
                        lambda **kw: (X, np.ones((2, 2), bool), {"time": np.arange(3), "lat": [0, 1], "lon": [0, 1]}))
    monkeypatch.setattr(io_utils, "dineof", fake_dineof)
    opts = load_dine_opts(profile=profile, alpha=0.123, numit=7, toliter=0.5)
    with pytest.raises(Stop):
        io_utils.run_reconstruction_pipeline("in.nc", "mask.nc", "v", str(tmp_path), dineof_kwargs=opts)
    for key, value in opts.items():
        assert seen[key] == value, key
