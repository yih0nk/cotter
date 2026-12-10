"""The bundled demo: data integrity, rendering and the CLI command."""

from __future__ import annotations

import json

import pytest

from cotter import demo
from cotter import evalstats as es
from cotter.cli import main


def test_bundled_data_is_real_and_well_formed():
    data = demo.load_demo_data()
    assert data["policy"].startswith("lerobot/")
    assert "placeholder" not in data["source"].lower()
    for key in ("clean", "changed"):
        outcomes = data[key]["outcomes"]
        assert len(outcomes) >= 100
        assert set(outcomes) <= {0, 1}
    assert len(data["clean"]["outcomes"]) >= len(data["changed"]["outcomes"])


def test_render_matches_the_statistics():
    data = demo.load_demo_data()
    text = demo.render_demo(data)
    clean = data["clean"]["outcomes"]
    s = es.summarize_rate(clean)
    assert f"{s.successes:>3d}/{s.n:<3d}" in text
    assert data["changed"]["label"] in text
    n = len(data["changed"]["outcomes"])
    c = es.compare_paired(clean[:n], data["changed"]["outcomes"])
    assert f"{100 * c.difference:+.1f} points" in text


def test_render_fits_a_100_column_terminal():
    assert max(len(line) for line in demo.render_demo().splitlines()) <= 100


def test_render_reports_undecided_and_decided_cases():
    base = {"policy": "lerobot/x", "task": "T", "source": "synthetic"}
    same = dict(base, clean={"label": "a", "outcomes": [1, 0] * 60}, changed={"label": "b", "outcomes": [1, 0] * 60})
    assert "not decided yet" in demo.render_demo(same)
    worse = dict(base, clean={"label": "a", "outcomes": [1] * 120}, changed={"label": "b", "outcomes": [0] * 120})
    text = demo.render_demo(worse)
    assert "the change made it worse" in text
    assert "could have stopped there" in text


def test_render_shows_the_spread_of_50_episode_slices():
    data = {
        "policy": "lerobot/x", "task": "T", "source": "synthetic",
        "clean": {"label": "a", "outcomes": [1] * 40 + [0] * 10 + [1] * 45 + [0] * 5},
        "changed": {"label": "b", "outcomes": [1] * 100},
    }
    assert "2 separate 50-episode evals, the same policy scores anywhere from 80% to 90%" in demo.render_demo(data)


def test_decided_at_is_the_first_crossing():
    a, b = [1] * 40, [0] * 40
    at = demo._decided_at(a, b)
    history = es.paired_e_process(a, b)
    assert history[at - 1] >= 20 > history[at - 2]
    assert demo._decided_at([1, 0] * 20, [1, 0] * 20) is None


def test_cli_demo_prints_and_saves_readable_files(tmp_path, capsys):
    assert main(["demo", "--save", str(tmp_path / "d")]) == 0
    out = capsys.readouterr().out
    assert "What is one eval worth?" in out
    clean, changed = tmp_path / "d" / "clean.json", tmp_path / "d" / "changed.json"
    assert json.loads(clean.read_text())["successes"] == demo.load_demo_data()["clean"]["outcomes"]
    n = len(json.loads(changed.read_text())["successes"])
    assert n == len(demo.load_demo_data()["changed"]["outcomes"])


def test_saved_files_feed_cotter_stats(tmp_path, capsys):
    paths = demo.save_demo_files(tmp_path)
    capsys.readouterr()
    code = main(["stats", str(paths[0])])
    assert code == 0
    assert "95% CI" in capsys.readouterr().out


@pytest.mark.parametrize("key", ["clean", "changed"])
def test_labels_are_plain_text(key):
    assert demo.load_demo_data()[key]["label"].strip()
