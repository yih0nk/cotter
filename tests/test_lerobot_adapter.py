"""Tests for the LeRobot adapter that run without LeRobot installed."""

import json
import sys

import numpy as np
import pytest

from cotter import lerobot as cl
from cotter.cli import main


class TestPerturbation:
    def test_parse_and_describe(self):
        p = cl.Perturbation.parse(["image_noise=10", "action_delay=2"])
        assert (p.image_noise, p.action_delay) == (10.0, 2)
        assert p.describe() == "image_noise=10, action_delay=2"
        assert cl.Perturbation().is_identity and cl.Perturbation().describe() == "none"

    @pytest.mark.parametrize("spec", ["bogus=1", "image_noise", "image_noise=abc"])
    def test_bad_specs_rejected(self, spec):
        with pytest.raises(ValueError):
            cl.Perturbation.parse([spec])

    @pytest.mark.parametrize("kwargs", [
        {"state_noise": -1}, {"frame_drop": 1.0}, {"image_shift": 1.5}, {"action_delay": -2}, {"brightness": -0.1},
    ])
    def test_invalid_values_rejected(self, kwargs):
        with pytest.raises(ValueError):
            cl.Perturbation(**kwargs)


class TestPerturbObservation:
    def _obs(self):
        return {
            "observation.images.top": np.full((2, 8, 8, 3), 100, dtype=np.uint8),
            "observation.state": np.zeros((2, 4), dtype=np.float32),
            "task": ["pick"],
        }

    def test_identity_leaves_everything_untouched(self):
        obs = self._obs()
        out = cl.perturb_observation(obs, cl.Perturbation(), np.random.default_rng(0))
        assert out["observation.images.top"] is obs["observation.images.top"]
        assert out["observation.state"] is obs["observation.state"]

    def test_state_noise_only_touches_state(self):
        obs = self._obs()
        out = cl.perturb_observation(obs, cl.Perturbation(state_noise=0.1), np.random.default_rng(0))
        assert out["observation.state"].dtype == np.float32
        assert np.abs(out["observation.state"]).max() > 0
        assert np.array_equal(out["observation.images.top"], obs["observation.images.top"])
        assert out["task"] == ["pick"]

    def test_image_noise_stays_uint8_in_range(self):
        out = cl.perturb_observation(self._obs(), cl.Perturbation(image_noise=80), np.random.default_rng(0))
        img = out["observation.images.top"]
        assert img.dtype == np.uint8 and img.std() > 0
        assert np.array_equal(out["observation.state"], np.zeros((2, 4), dtype=np.float32))

    def test_negligible_noise_does_not_darken_pixels(self):
        out = cl.perturb_observation(self._obs(), cl.Perturbation(image_noise=1e-6), np.random.default_rng(0))
        assert np.array_equal(out["observation.images.top"], self._obs()["observation.images.top"])

    def test_brightness_scales_and_clips(self):
        dark = cl.perturb_observation(self._obs(), cl.Perturbation(brightness=0.5), np.random.default_rng(0))
        bright = cl.perturb_observation(self._obs(), cl.Perturbation(brightness=5.0), np.random.default_rng(0))
        assert dark["observation.images.top"].max() == 50
        assert bright["observation.images.top"].max() == 255

    def test_image_shift_moves_pixels(self):
        obs = {"cam": np.zeros((1, 4, 4, 3), dtype=np.uint8)}
        obs["cam"][0, 0, 0] = 255
        out = cl.perturb_observation(obs, cl.Perturbation(image_shift=2), np.random.default_rng(0))
        assert out["cam"][0, 2, 2, 0] == 255 and out["cam"][0, 0, 0, 0] == 0

    def test_nested_dicts(self):
        obs = {"pixels": {"top": np.full((4, 4, 3), 10, dtype=np.uint8)}}
        out = cl.perturb_observation(obs, cl.Perturbation(brightness=2.0), np.random.default_rng(0))
        assert out["pixels"]["top"].max() == 20


class FakeVecEnv:
    num_envs = 1
    descriptor = "fake"

    def __init__(self):
        self.actions = []
        self.t = 0

    def reset(self, *, seed=None, options=None):
        self.t = 0
        return {"state": np.zeros((1, 2), dtype=np.float32)}, {}

    def step(self, action):
        self.actions.append(np.array(action))
        self.t += 1
        obs = {"state": np.full((1, 2), self.t, dtype=np.float32)}
        return obs, np.zeros(1), np.array([False]), np.array([False]), {}


class TestPerturbedVectorEnv:
    def test_delegates_attributes(self):
        env = cl.PerturbedVectorEnv(FakeVecEnv(), cl.Perturbation(state_noise=0.1))
        assert env.num_envs == 1 and env.descriptor == "fake"

    def test_same_seed_same_noise(self):
        def first_obs():
            env = cl.PerturbedVectorEnv(FakeVecEnv(), cl.Perturbation(state_noise=0.1), seed=3)
            return env.reset(seed=[7])[0]["state"]

        assert np.array_equal(first_obs(), first_obs())

    def test_action_delay_shifts_actions(self):
        inner = FakeVecEnv()
        env = cl.PerturbedVectorEnv(inner, cl.Perturbation(action_delay=2))
        env.reset(seed=[0])
        for i in range(5):
            env.step(np.full((1, 1), float(i)))
        assert [float(a[0, 0]) for a in inner.actions] == [0.0, 0.0, 0.0, 1.0, 2.0]

    def test_action_noise_changes_action(self):
        inner = FakeVecEnv()
        env = cl.PerturbedVectorEnv(inner, cl.Perturbation(action_noise=0.5))
        env.reset(seed=[0])
        env.step(np.zeros((1, 3), dtype=np.float32))
        assert np.abs(inner.actions[0]).max() > 0 and inner.actions[0].dtype == np.float32

    def test_frame_drop_repeats_observation(self):
        env = cl.PerturbedVectorEnv(FakeVecEnv(), cl.Perturbation(frame_drop=0.999))
        first, _ = env.reset(seed=[0])
        seen, *_ = env.step(np.zeros((1, 1)))
        assert np.array_equal(seen["state"], first["state"])


def _fake_evaluate(rates):
    calls = []

    def fake(policy, env_type, task=None, n_episodes=50, seed=1000, batch_size=10, device="cpu",
             perturbation=None, overrides=(), output_dir=None):
        perturbed = bool(overrides) or (perturbation is not None and not perturbation.is_identity)
        rate = rates["b" if perturbed or policy == "other" else "a"]
        outcomes = [((s * 7919) % 100) / 100 < rate for s in range(seed, seed + n_episodes)]
        calls.append((policy, seed, n_episodes, perturbed))
        return cl.LeRobotEval(policy, env_type, task, seed, {}, list(overrides), {"t/0": outcomes}, {"t/0": []}, 1.0, "x")

    return fake, calls


class TestRunAb:
    def test_single_arm_runs_all_episodes(self, monkeypatch):
        fake, calls = _fake_evaluate({"a": 0.8, "b": 0.8})
        monkeypatch.setattr(cl, "evaluate", fake)
        result = cl.run_ab("p", "aloha", max_episodes=50, chunk=20, log=lambda m: None)
        assert result.b is None and result.episodes == 50 and len(result.a.successes) == 50
        assert [c[1] for c in calls] == [1000, 1020, 1040]

    def test_clear_gap_stops_early_on_shared_seeds(self, monkeypatch):
        fake, calls = _fake_evaluate({"a": 0.9, "b": 0.1})
        monkeypatch.setattr(cl, "evaluate", fake)
        result = cl.run_ab("p", "aloha", max_episodes=200, chunk=20,
                           perturbation=cl.Perturbation(image_noise=50), log=lambda m: None)
        assert result.stopped_early and result.episodes < 200
        assert len(result.a.successes) == len(result.b.successes) == result.episodes
        assert {c[1] for c in calls if not c[3]} == {c[1] for c in calls if c[3]}

    def test_no_early_stop_flag(self, monkeypatch):
        fake, _ = _fake_evaluate({"a": 0.9, "b": 0.1})
        monkeypatch.setattr(cl, "evaluate", fake)
        result = cl.run_ab("p", "aloha", max_episodes=60, chunk=20, compare_policy="other",
                           stop_when_decided=False, log=lambda m: None)
        assert not result.stopped_early and result.episodes == 60


class TestCliLerobot:
    def test_list_perturbations(self, capsys):
        assert main(["lerobot", "--list-perturbations"]) == 0
        assert "image_noise" in capsys.readouterr().out

    def test_missing_lerobot_is_a_clear_error(self, monkeypatch, capsys):
        monkeypatch.setitem(sys.modules, "lerobot", None)
        monkeypatch.setitem(sys.modules, "lerobot.scripts.lerobot_eval", None)
        assert main(["lerobot", "--policy", "p", "--env", "aloha", "--episodes", "2"]) == 2
        assert "pip install" in capsys.readouterr().err

    def test_policy_and_env_required(self, capsys):
        assert main(["lerobot", "--policy", "p"]) == 2
        assert "--policy and --env" in capsys.readouterr().err

    def test_bad_perturbation_is_usage_error(self, capsys):
        assert main(["lerobot", "--policy", "p", "--env", "aloha", "--perturb", "nope=1"]) == 2

    def test_ab_output_and_report(self, monkeypatch, tmp_path, capsys):
        fake, _ = _fake_evaluate({"a": 0.9, "b": 0.1})
        monkeypatch.setattr(cl, "evaluate", fake)
        report = tmp_path / "r.json"
        rc = main(["lerobot", "--policy", "p", "--env", "aloha", "--perturb", "image_noise=40",
                   "--episodes", "200", "--report", str(report)])
        out = capsys.readouterr().out
        assert rc == 1 and "A is better" in out and "stopped after" in out
        data = json.loads(report.read_text())
        assert data["comparison"]["design"] == "paired" and data["run"]["stopped_early"]

    def test_single_policy_output(self, monkeypatch, capsys):
        fake, _ = _fake_evaluate({"a": 0.8, "b": 0.8})
        monkeypatch.setattr(cl, "evaluate", fake)
        assert main(["lerobot", "--policy", "p", "--env", "aloha", "--episodes", "40"]) == 0
        assert "anytime-valid interval" in capsys.readouterr().out


class TestEvaluateVideoBudget:
    """evaluate() drives LeRobot's eval_main; a stand-in module records what it was asked to do."""

    def _fake_lerobot(self, monkeypatch, seen):
        import types
        from pathlib import Path

        le = types.SimpleNamespace()
        le.make_env = lambda *a, **k: {"aloha": {0: object()}}

        def eval_policy_all(**kwargs):
            seen.update(kwargs)

        def eval_main():
            out = Path(next(a for a in sys.argv if a.startswith("--output_dir=")).split("=", 1)[1])
            le.eval_policy_all(max_episodes_rendered=10, videos_dir=out / "videos")
            out.mkdir(parents=True, exist_ok=True)
            entry = {"task_group": "aloha", "task_id": 0, "metrics": {"successes": [True, False], "sum_rewards": [3.0, 0.0]}}
            (out / "eval_info.json").write_text(json.dumps({"per_task": [entry], "overall": {"eval_s": 1.5}}))

        le.eval_policy_all = eval_policy_all
        le.eval_main = eval_main
        monkeypatch.setattr(cl, "_import_lerobot_eval", lambda: le)
        monkeypatch.setitem(sys.modules, "lerobot", types.SimpleNamespace(__version__="0.0-test"))
        return le

    def test_no_video_by_default(self, monkeypatch, tmp_path):
        seen: dict = {}
        le = self._fake_lerobot(monkeypatch, seen)
        original = le.eval_policy_all
        result = cl.evaluate("some/policy", "aloha", n_episodes=2, output_dir=tmp_path)
        assert seen == {"max_episodes_rendered": 0, "videos_dir": None}
        assert result.tasks == {"aloha/0": [True, False]}
        assert result.rewards == {"aloha/0": [3.0, 0.0]}
        assert le.eval_policy_all is original

    def test_videos_are_opt_in(self, monkeypatch, tmp_path):
        seen: dict = {}
        self._fake_lerobot(monkeypatch, seen)
        cl.evaluate("some/policy", "aloha", n_episodes=2, output_dir=tmp_path, videos=3)
        assert seen == {"max_episodes_rendered": 3, "videos_dir": tmp_path / "videos"}

    def test_output_dir_is_created(self, monkeypatch, tmp_path):
        le = self._fake_lerobot(monkeypatch, {})
        le.eval_main = lambda: (tmp_path / "new" / "dir" / "eval_info.json").write_text(json.dumps({"per_task": []}))
        cl.evaluate("some/policy", "aloha", n_episodes=2, output_dir=tmp_path / "new" / "dir")
        assert (tmp_path / "new" / "dir").is_dir()

    def test_negative_video_count_is_rejected(self):
        with pytest.raises(ValueError, match="videos"):
            cl.evaluate("some/policy", "aloha", videos=-1)
