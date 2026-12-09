"""Tests for optional-dependency handling and the light import path."""

import subprocess
import sys

import pytest

from cotter._deps import MissingDependencyError, is_instance_of, require
from cotter.cli import main


class TestRequire:
    def test_returns_installed_module(self):
        assert require("json", "x", "testing").__name__ == "json"

    def test_missing_module_names_the_extra(self):
        with pytest.raises(MissingDependencyError, match=r'pip install "cotterbot\[sb3\]"'):
            require("definitely_not_installed_pkg", "sb3", "loading a policy")

    def test_is_an_import_error(self):
        assert issubclass(MissingDependencyError, ImportError)


class TestIsInstanceOf:
    def test_unloaded_module_is_never_a_match(self):
        assert not is_instance_of(object(), "module_that_was_never_imported", "Thing")

    def test_loaded_module_matches(self):
        import decimal

        assert is_instance_of(decimal.Decimal(1), "decimal", "Decimal")
        assert not is_instance_of(1.0, "decimal", "Decimal")


class TestLightImport:
    def test_import_and_stats_cli_do_not_load_heavy_packages(self, tmp_path):
        (tmp_path / "a.json").write_text("[1, 0, 1, 1]")
        code = (
            "import sys, cotter\n"
            "from cotter.cli import main\n"
            f"rc = main(['stats', r'{tmp_path / 'a.json'}'])\n"
            "heavy = [m for m in ('torch', 'stable_baselines3', 'mujoco') if m in sys.modules]\n"
            "sys.exit(1 if heavy or rc else 0)\n"
        )
        assert subprocess.run([sys.executable, "-c", code], capture_output=True).returncode == 0

    def test_unknown_attribute_raises(self):
        import cotter

        with pytest.raises(AttributeError):
            cotter.not_a_real_name

    def test_every_export_resolves(self):
        import cotter

        assert all(hasattr(cotter, name) for name in cotter.__all__)


class TestCliMissingDependency:
    def test_run_reports_missing_extra(self, monkeypatch, tmp_path, capsys):
        import cotter.pipeline as pipeline

        def boom(*args, **kwargs):
            raise MissingDependencyError('needs x; install it with: pip install "cotterbot[sim]"')

        monkeypatch.setattr(pipeline, "run_from_config", boom)
        cfg = tmp_path / "run.yaml"
        cfg.write_text("env: InvertedPendulum-v5\nsuccess: {type: min_length, value: 10}\nperformance: {p0: 0.5, p1: 0.9}\n")
        rc = main(["run", "--policy", "p.zip", "--config", str(cfg)])
        assert rc == 2
        assert "cotterbot[sim]" in capsys.readouterr().err
