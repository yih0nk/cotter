"""Tests for the `cotter stats` CLI."""

import json

from cotter.cli import main


def _write(path, outcomes):
    path.write_text(json.dumps(outcomes))
    return str(path)


class TestCliStats:
    def test_single_eval_summary(self, tmp_path, capsys):
        rc = main(["stats", _write(tmp_path / "a.json", [1] * 40 + [0] * 10)])
        out = capsys.readouterr().out
        assert rc == 0
        assert "40/50 = 80.0%" in out and "anytime-valid" in out and "smallest improvement" in out

    def test_claim_mismatch_exits_one(self, tmp_path, capsys):
        rc = main(["stats", _write(tmp_path / "a.json", [1] * 10 + [0] * 40), "--claim", "0.83", "--claim-n", "500"])
        assert rc == 1
        assert "NOT consistent" in capsys.readouterr().out

    def test_claim_match_exits_zero(self, tmp_path, capsys):
        rc = main(["stats", _write(tmp_path / "a.json", [1] * 41 + [0] * 9), "--claim", "0.83"])
        assert rc == 0
        assert "consistent with" in capsys.readouterr().out

    def test_compare_reports_needed_episodes(self, tmp_path, capsys):
        a = _write(tmp_path / "a.json", [1] * 34 + [0] * 16)
        b = _write(tmp_path / "b.json", [1] * 40 + [0] * 10)
        rc = main(["stats", a, b])
        out = capsys.readouterr().out
        assert rc == 0
        assert "no detectable difference" in out and "episodes per policy" in out
        assert "(Boschloo's exact test)" in out and "boschloo_exact" not in out

    def test_gate_fails_on_significant_drop(self, tmp_path, capsys):
        a = _write(tmp_path / "a.json", [1] * 45 + [0] * 5)
        b = _write(tmp_path / "b.json", [1] * 10 + [0] * 40)
        assert main(["stats", a, b, "--gate"]) == 1
        assert "A is better" in capsys.readouterr().out
        assert main(["stats", b, a, "--gate"]) == 0

    def test_paired_output(self, tmp_path, capsys):
        a = _write(tmp_path / "a.json", [0] * 30 + [1] * 30)
        b = _write(tmp_path / "b.json", [1] * 60)
        rc = main(["stats", a, b, "--paired"])
        out = capsys.readouterr().out
        assert rc == 0 and "only B solved: 30" in out and "B is better" in out
        assert "(exact McNemar test)" in out

    def test_paired_length_mismatch_is_usage_error(self, tmp_path, capsys):
        a = _write(tmp_path / "a.json", [1, 0])
        b = _write(tmp_path / "b.json", [1, 0, 1])
        assert main(["stats", a, b, "--paired"]) == 2
        assert "equal length" in capsys.readouterr().err

    def test_json_output(self, tmp_path, capsys):
        rc = main(["stats", _write(tmp_path / "a.json", [1, 1, 0, 1]), "--json"])
        data = json.loads(capsys.readouterr().out)
        assert rc == 0 and data["tasks"]["all"]["successes"] == 3

    def test_multi_task_file_pools(self, tmp_path, capsys):
        path = tmp_path / "eval_info.json"
        path.write_text(json.dumps({"per_task": [
            {"task_group": "libero", "task_id": 0, "metrics": {"successes": [True, False]}},
            {"task_group": "libero", "task_id": 1, "metrics": {"successes": [True, True]}},
        ]}))
        assert main(["stats", str(path)]) == 0
        out = capsys.readouterr().out
        assert "libero/0" in out and "all tasks: 3/4" in out

    def test_bad_file_and_flags_exit_two(self, tmp_path, capsys):
        assert main(["stats", str(tmp_path / "missing.json")]) == 2
        a = _write(tmp_path / "a.json", [1, 0])
        assert main(["stats", a, "--paired"]) == 2
        assert main(["stats", a, "--claim-n", "5"]) == 2
        assert main(["stats", a, "--confidence", "2"]) == 2


class TestCliPlan:
    def test_episodes_needed(self, capsys):
        assert main(["plan", "--baseline", "0.5", "--target", "0.6"]) == 0
        out = capsys.readouterr().out
        assert "about 388 episodes" in out and "with 50 episodes each" in out

    def test_detectable_gain(self, capsys):
        assert main(["plan", "--baseline", "0.8", "--episodes", "50"]) == 0
        out = capsys.readouterr().out
        assert "17.5 points" in out and "interval of about" in out

    def test_out_of_reach(self, capsys):
        assert main(["plan", "--baseline", "0.9", "--episodes", "3"]) == 0
        assert "cannot reliably detect" in capsys.readouterr().out

    def test_usage_errors(self, capsys):
        assert main(["plan", "--baseline", "0.8"]) == 2
        assert main(["plan", "--baseline", "0.8", "--target", "0.9", "--episodes", "5"]) == 2
        assert main(["plan", "--baseline", "0.8", "--target", "0.8"]) == 2
        assert main(["plan", "--baseline", "1.5", "--episodes", "50"]) == 2
