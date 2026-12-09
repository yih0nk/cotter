"""Tests for report cards (run without LeRobot via a fake evaluate)."""

import json

import pytest

from cotter import card as cc
from cotter import lerobot as cl
from cotter.cli import main

CONFIG = """
policy: some/policy
env: aloha
task: Cube-v0
seed: 100
baseline_episodes: 60
episodes: 40
chunk: 20
claim: {rate: 0.8, n: 500}
conditions:
  - image_noise=20
  - action_delay=1
  - policy.n_action_steps=50
"""


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "card.yaml"
    path.write_text(CONFIG)
    return path


@pytest.fixture
def fake_eval(monkeypatch):
    calls = []

    def fake(policy, env_type, task=None, n_episodes=50, seed=1000, batch_size=10, device="cpu",
             perturbation=None, overrides=(), output_dir=None):
        noisy = perturbation is not None and perturbation.image_noise > 0
        rate = 0.1 if noisy else 0.8
        outcomes = [((s * 7919) % 100) / 100 < rate for s in range(seed, seed + n_episodes)]
        calls.append((seed, n_episodes, noisy, tuple(overrides)))
        return cl.LeRobotEval(policy, env_type, task, seed, {}, list(overrides), {"t/0": outcomes},
                              {"t/0": [1.0] * n_episodes}, 1.0, "0.7.0")

    monkeypatch.setattr(cl, "evaluate", fake)
    return calls


class TestCondition:
    def test_splits_perturbations_and_overrides(self):
        c = cc.Condition.parse("image_noise=20 policy.n_action_steps=50")
        assert c.perturbation.image_noise == 20 and c.overrides == ["policy.n_action_steps=50"]
        assert c.slug == "image_noise_20_policy.n_action_steps_50"

    @pytest.mark.parametrize("spec", ["", "nonsense", "image_noise=abc", "typo_noise=3"])
    def test_bad_conditions_rejected(self, spec):
        with pytest.raises(cc.CardConfigError):
            cc.Condition.parse(spec)


class TestConfig:
    def test_loads(self, config):
        cfg = cc.CardConfig.load(config)
        assert (cfg.policy, cfg.seed, cfg.claim_rate, len(cfg.conditions)) == ("some/policy", 100, 0.8, 3)

    @pytest.mark.parametrize("text,match", [
        ("env: aloha\n", "'policy' is required"),
        ("policy: p\nenv: e\nbogus: 1\n", "unknown keys"),
        ("policy: p\nenv: e\nconditions: [image_noise=1, image_noise=1]\n", "unique"),
        ("policy: p\nenv: e\nepisodes: 900\n", "cannot exceed"),
        ("policy: p\nenv: e\nconditions: image_noise=1\n", "list of strings"),
    ])
    def test_invalid_configs(self, tmp_path, text, match):
        path = tmp_path / "bad.yaml"
        path.write_text(text)
        with pytest.raises(cc.CardConfigError, match=match):
            cc.CardConfig.load(path)

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            cc.CardConfig.load(tmp_path / "nope.yaml")

    def test_shipped_example_is_valid(self):
        cfg = cc.CardConfig.load("examples/report_card/act_transfer_cube.yaml")
        assert cfg.baseline_episodes == 500 and len(cfg.conditions) == 14


class TestRunAndSummarize:
    def test_runs_every_condition_on_shared_seeds(self, config, fake_eval, tmp_path):
        cfg = cc.CardConfig.load(config)
        cc.run_card(cfg, tmp_path / "out", log=lambda m: None)
        assert [c[:2] for c in fake_eval[:3]] == [(100, 20), (120, 20), (140, 20)]
        saved = json.loads((tmp_path / "out" / "image_noise_20.json").read_text())
        assert len(saved["successes"]) == 40 and saved["perturbation"] == "image_noise=20"

    def test_resume_skips_finished_work(self, config, fake_eval, tmp_path):
        cfg = cc.CardConfig.load(config)
        cc.run_card(cfg, tmp_path / "out", log=lambda m: None)
        first = len(fake_eval)
        cc.run_card(cfg, tmp_path / "out", log=lambda m: None)
        assert len(fake_eval) == first

    def test_summary_flags_the_harmful_condition(self, config, fake_eval, tmp_path):
        cfg = cc.CardConfig.load(config)
        cc.run_card(cfg, tmp_path / "out", log=lambda m: None)
        card = cc.summarize(cfg, tmp_path / "out")
        by_id = {c["id"]: c for c in card["conditions"]}
        assert card["status"] == "complete" and card["baseline"]["n"] == 60
        assert by_id["image_noise_20"]["verdict"] == "worse" and by_id["image_noise_20"]["group"] == "Camera noise"
        assert by_id["action_delay_1"]["verdict"] == "not decided" and by_id["action_delay_1"]["diff"] == 0
        assert by_id["policy.n_action_steps_50"]["group"] == "Other"
        assert card["claim"]["consistent"]
        text = cc.render_text(card)
        assert "image_noise=20" in text and "worse" in text and "consistent with" in text

    def test_slices_show_how_much_a_50_episode_eval_moves(self, config, tmp_path):
        import json

        cfg = cc.CardConfig.load(config)
        out = tmp_path / "out"
        out.mkdir()
        outcomes = [1] * 40 + [0] * 10 + [1] * 45 + [0] * 5 + [1] * 30
        (out / "baseline.json").write_text(json.dumps({"successes": outcomes, "seconds": 1.0}))
        card = cc.summarize(cfg, out)
        assert card["baseline"]["slices_of_50"] == [0.8, 0.9]
        assert "2 consecutive 50-episode slices of this run range from 80% to 90%" in cc.render_text(card)

    def test_short_baselines_have_no_slice_line(self, config, fake_eval, tmp_path):
        cfg = cc.CardConfig.load(config)
        cc.run_card(cfg, tmp_path / "out", log=lambda m: None)
        card = cc.summarize(cfg, tmp_path / "out")
        assert len(card["baseline"]["slices_of_50"]) == 1
        assert "slices" not in cc.render_text(card)

    def test_partial_results_are_marked(self, config, fake_eval, tmp_path):
        cfg = cc.CardConfig.load(config)
        out = tmp_path / "out"
        out.mkdir()
        cc._run_one(cfg, out, "baseline", 20, None, lambda m: None)
        card = cc.summarize(cfg, out)
        assert card["status"] == "partial" and card["conditions"] == []
        assert "partial" in cc.render_text(card)

    def test_summary_without_results(self, config, tmp_path):
        with pytest.raises(FileNotFoundError):
            cc.summarize(cc.CardConfig.load(config), tmp_path / "empty")


class TestCliCard:
    def test_run_and_json(self, config, fake_eval, tmp_path, capsys):
        out_json = tmp_path / "card.json"
        rc = main(["card", str(config), "--out", str(tmp_path / "out"), "--json", str(out_json)])
        assert rc == 0
        assert "baseline: " in capsys.readouterr().out
        assert json.loads(out_json.read_text())["policy"] == "some/policy"

    def test_summary_only_needs_results(self, config, tmp_path, capsys):
        assert main(["card", str(config), "--out", str(tmp_path / "none"), "--summary-only"]) == 2
        assert "no baseline results" in capsys.readouterr().err

    def test_bad_config_exits_two(self, tmp_path, capsys):
        bad = tmp_path / "bad.yaml"
        bad.write_text("env: aloha\n")
        assert main(["card", str(bad), "--out", str(tmp_path / "o")]) == 2
