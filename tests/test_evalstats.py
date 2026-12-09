"""Tests for statistics on recorded eval outcomes."""

import json

import numpy as np
import pytest

from cotter import evalstats as es


class TestIntervals:
    def test_wilson_matches_known_value(self):
        lo, hi = es.wilson_interval(3, 4)
        assert lo == pytest.approx(0.300642, abs=1e-5)
        assert hi == pytest.approx(0.954413, abs=1e-5)

    def test_wilson_degenerate_counts(self):
        assert es.wilson_interval(0, 10)[0] == 0.0
        assert es.wilson_interval(10, 10)[1] == 1.0

    def test_bad_counts_rejected(self):
        with pytest.raises(ValueError):
            es.wilson_interval(5, 4)
        with pytest.raises(ValueError):
            es.confidence_sequence(1, 0)

    def test_confidence_sequence_is_wider_than_wilson(self):
        w = es.wilson_interval(415, 500)
        cs = es.confidence_sequence(415, 500)
        assert cs[0] < w[0] < w[1] < cs[1]

    def test_confidence_sequence_contains_estimate(self):
        for k, n in [(0, 5), (5, 5), (1, 3), (40, 50)]:
            lo, hi = es.confidence_sequence(k, n)
            assert 0.0 <= lo <= k / n <= hi <= 1.0

    def test_confidence_sequence_covers_at_every_step(self):
        rng = np.random.default_rng(0)
        misses = 0
        for _ in range(200):
            p = rng.uniform(0.05, 0.95)
            k = np.cumsum(rng.random(150) < p)
            if any(not lo <= p <= hi for lo, hi in (es.confidence_sequence(int(k[n - 1]), n) for n in range(1, 151))):
                misses += 1
        assert misses / 200 <= 0.05

    def test_summarize_rate(self):
        s = es.summarize_rate([True, True, False, True])
        assert (s.n, s.successes, s.rate) == (4, 3, 0.75)
        assert s.exact[0] <= s.wilson[0]


class TestUnpaired:
    def test_clear_difference_is_significant(self):
        c = es.compare_unpaired([True] * 20 + [False] * 80, [True] * 80 + [False] * 20)
        assert c.significant and c.verdict == "B is better"
        assert c.difference == pytest.approx(0.6)
        assert c.difference_ci[0] > 0

    def test_identical_evals_show_nothing(self):
        a = [True] * 30 + [False] * 20
        c = es.compare_unpaired(a, a)
        assert not c.significant and c.verdict == "no detectable difference"
        assert c.difference_ci[0] < 0 < c.difference_ci[1]

    def test_worse_candidate(self):
        c = es.compare_unpaired([True] * 90 + [False] * 10, [True] * 50 + [False] * 50)
        assert c.verdict == "A is better"

    def test_large_samples_fall_back_to_fisher(self):
        c = es.compare_unpaired([True] * 600, [True] * 590 + [False] * 10)
        assert c.method == "fisher_exact_two_sided"


class TestPaired:
    def test_requires_equal_length(self):
        with pytest.raises(ValueError):
            es.compare_paired([True], [True, False])

    def test_counts_discordant_pairs(self):
        a = [True, True, False, False, True]
        b = [True, False, True, True, True]
        c = es.compare_paired(a, b)
        assert (c.a_only, c.b_only) == (1, 2)
        assert c.difference == pytest.approx(0.2)

    def test_full_agreement_is_not_evidence(self):
        c = es.compare_paired([True, False] * 10, [True, False] * 10)
        assert c.p_value == 1.0 and not c.significant and c.notes

    def test_consistent_winner_detected(self):
        a = [False] * 30 + [True] * 30
        b = [True] * 60
        c = es.compare_paired(a, b)
        assert c.significant and c.anytime_significant and c.verdict == "B is better"

    def test_e_process_controls_false_positives_under_peeking(self):
        rng = np.random.default_rng(1)
        hits = sum(
            max(es.paired_e_process(rng.random(150) < 0.7, rng.random(150) < 0.7)) >= 20
            for _ in range(600)
        )
        assert hits / 600 <= 0.05

    def test_e_process_starts_at_one_for_concordant_pairs(self):
        assert es.paired_e_process([True, False], [True, False]) == [1.0, 1.0]


class TestPlanning:
    def test_more_episodes_for_smaller_gaps(self):
        assert es.episodes_needed(0.8, 0.85) > es.episodes_needed(0.8, 0.95)

    def test_matches_textbook_two_proportion_size(self):
        assert es.episodes_needed(0.5, 0.6) == 388

    def test_correlated_pairs_need_fewer_episodes(self):
        loose = es.episodes_needed(0.8, 0.9, paired=True)
        tight = es.episodes_needed(0.8, 0.9, paired=True, discordance=0.12)
        assert tight < loose

    def test_equal_rates_rejected(self):
        with pytest.raises(ValueError):
            es.episodes_needed(0.8, 0.8)

    def test_detectable_difference_shrinks_with_n(self):
        small, large = es.detectable_difference(50, 0.8), es.detectable_difference(500, 0.8)
        assert small > large > 0
        assert es.power_two_rates(0.8, 0.8 + small, 50) == pytest.approx(0.8, abs=1e-6)

    def test_detectable_difference_out_of_reach(self):
        assert es.detectable_difference(3, 0.9) is None


class TestClaim:
    def test_consistent_claim(self):
        check = es.check_claim([True] * 41 + [False] * 9, 0.83, 500)
        assert check.consistent and check.method.startswith("boschloo")

    def test_inconsistent_claim(self):
        check = es.check_claim([True] * 20 + [False] * 80, 0.83)
        assert not check.consistent and check.method.startswith("binomial")


class TestLoadOutcomes:
    def test_lerobot_eval_info(self, tmp_path):
        path = tmp_path / "eval_info.json"
        path.write_text(json.dumps({
            "per_task": [
                {"task_group": "pusht", "task_id": 0, "metrics": {"successes": [True, False]}},
                {"task_group": "pusht", "task_id": 1, "metrics": {"successes": [True, True]}},
            ],
            "overall": {"pc_success": 75.0},
        }))
        tasks = es.load_outcomes(path)
        assert tasks == {"pusht/0": [True, False], "pusht/1": [True, True]}
        assert es.pooled(tasks) == [True, False, True, True]

    def test_legacy_per_episode_layout(self, tmp_path):
        path = tmp_path / "old.json"
        path.write_text(json.dumps({"per_episode": [{"success": True}, {"success": False}]}))
        assert es.load_outcomes(path) == {"all": [True, False]}

    def test_json_list_and_text(self, tmp_path):
        (tmp_path / "a.json").write_text("[1, 0, true]")
        (tmp_path / "b.txt").write_text("1 0\n1,1\n")
        assert es.load_outcomes(tmp_path / "a.json") == {"all": [True, False, True]}
        assert es.load_outcomes(tmp_path / "b.txt") == {"all": [True, False, True, True]}

    def test_unknown_format_explains_itself(self, tmp_path):
        (tmp_path / "x.json").write_text('{"foo": 1}')
        with pytest.raises(es.OutcomeFormatError, match="eval_info.json"):
            es.load_outcomes(tmp_path / "x.json")
        (tmp_path / "y.json").write_text("[0.5, 1]")
        with pytest.raises(es.OutcomeFormatError, match="0.5"):
            es.load_outcomes(tmp_path / "y.json")

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            es.load_outcomes(tmp_path / "nope.json")


class TestRewards:
    def _info(self, tmp_path, name, rewards):
        path = tmp_path / name
        path.write_text(json.dumps({"per_task": [{
            "task_group": "aloha", "task_id": 0,
            "metrics": {"successes": [r > 100 for r in rewards], "sum_rewards": rewards},
        }]}))
        return path

    def test_load_rewards(self, tmp_path):
        path = self._info(tmp_path, "a.json", [10.0, 200.0])
        assert es.load_rewards(path) == {"aloha/0": [10.0, 200.0]}
        (tmp_path / "plain.json").write_text("[1, 0]")
        assert es.load_rewards(tmp_path / "plain.json") == {}
        assert es.load_rewards(tmp_path / "missing.json") == {}

    def test_paired_shift_detected(self):
        a = [float(x) for x in range(40)]
        b = [x + 5 for x in a]
        r = es.compare_rewards(a, b, paired=True)
        assert r.significant and r.effect == 1.0 and r.method.startswith("wilcoxon")

    def test_paired_identical_is_not_evidence(self):
        r = es.compare_rewards([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], paired=True)
        assert r.p_value == 1.0 and not r.significant

    def test_unpaired_uses_mann_whitney(self):
        r = es.compare_rewards([1.0] * 30, [2.0] * 25)
        assert r.significant and r.effect == 1.0 and r.method.startswith("mann_whitney")

    def test_paired_length_mismatch(self):
        with pytest.raises(ValueError):
            es.compare_rewards([1.0], [1.0, 2.0], paired=True)

    def test_cli_prints_reward_line(self, tmp_path, capsys):
        from cotter.cli import main

        a = self._info(tmp_path, "a.json", [float(x) for x in range(90, 130)])
        b = self._info(tmp_path, "b.json", [float(x) for x in range(140, 180)])
        assert main(["stats", str(a), str(b), "--paired"]) == 0
        assert "episode reward: median" in capsys.readouterr().out
