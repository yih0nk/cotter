"""A guided tour on recorded results, with nothing to install or simulate."""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

from cotter import evalstats as es


def load_demo_data() -> dict:
    """Recorded episode outcomes that ship with the package."""
    text = resources.files("cotter").joinpath("data/demo_act_transfer_cube.json").read_text()
    return json.loads(text)


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _rate_line(label: str, outcomes: list[int]) -> str:
    s = es.summarize_rate(outcomes)
    width = 100 * (s.wilson[1] - s.wilson[0])
    return (
        f"   {label:<19s}{s.successes:>3d}/{s.n:<3d} = {_pct(s.rate)}   "
        f"95% CI [{_pct(s.wilson[0])}, {_pct(s.wilson[1])}]   ({width:.0f} points wide)"
    )


def render_demo(data: dict | None = None) -> str:
    """The text `cotter demo` prints."""
    data = data or load_demo_data()
    clean = data["clean"]["outcomes"]
    changed = data["changed"]["outcomes"]
    n_pair = min(len(clean), len(changed))
    first = min(50, len(clean))
    full = es.summarize_rate(clean)
    lines = [
        "Cotter demo. Everything below is computed from recorded episodes, nothing is simulated now.",
        f"Policy: {data['policy']}",
        f"Task:   {data['task']} ({data['source']})",
        "",
        "1. What is one eval worth?",
        _rate_line(f"first {first} episodes", clean[:first]),
        _rate_line(f"all {len(clean)} episodes", clean),
    ]
    slices = [sum(clean[i:i + 50]) / 50 for i in range(0, len(clean) - 49, 50)]
    if len(slices) >= 2:
        lines.append(
            f"   Cut into {len(slices)} separate 50-episode evals, the same policy scores anywhere "
            f"from {100 * min(slices):.0f}% to {100 * max(slices):.0f}%."
        )
    gain = es.detectable_difference(first, full.rate) if full.rate < 1.0 else None
    if gain is not None:
        lines.append(
            f"   Two policies compared at {first} episodes each need to differ by about "
            f"{100 * gain:.0f} points before you would reliably see it."
        )
    c = es.compare_paired(clean[:n_pair], changed[:n_pair])
    lines += [
        "",
        f"2. Did a change make it worse? ({data['changed']['label']}, same {n_pair} seeds)",
        f"   clean {_pct(c.rate_a)}  ->  changed {_pct(c.rate_b)}",
        f"   difference {100 * c.difference:+.1f} points, 95% CI "
        f"[{100 * c.difference_ci[0]:+.1f}, {100 * c.difference_ci[1]:+.1f}], p = {c.p_value:.3g} (exact McNemar test)",
        f"   seeds only the clean run solved: {c.a_only}, only the changed run solved: {c.b_only}",
        f"   anytime-valid e-value {c.e_value_peak:.3g} (decided at 20)",
        f"   => {_verdict(c)}",
    ]
    decided_at = _decided_at(clean[:n_pair], changed[:n_pair])
    if decided_at is not None and decided_at < n_pair:
        lines.append(
            f"   The e-value crossed 20 after {decided_at} episodes, so the run could have stopped there."
        )
    target = full.rate + 0.05
    if target < 1.0:
        need = es.episodes_needed(full.rate, target)
        lines += [
            "",
            "3. How many episodes does the next comparison need?",
            f"   To tell {_pct(full.rate)} from {_pct(target)}: about {need} episodes per policy (80% power).",
            f"   With 50 each you would catch that improvement "
            f"{_pct(es.power_two_rates(full.rate, target, 50))} of the time.",
        ]
    lines += [
        "",
        "Try it on your own results:",
        "   cotter stats path/to/eval_info.json                  one eval",
        "   cotter stats old.json new.json --paired              two evals on the same seeds",
        "   cotter plan --baseline 0.8 --target 0.9              plan the next one",
        '   pip install "cotterbot[lerobot]"                     then: cotter lerobot --help',
    ]
    return "\n".join(lines)


def _verdict(c: es.Comparison) -> str:
    if not c.anytime_significant:
        return "not decided yet; run more episodes"
    return "the change made it worse" if c.difference < 0 else "the change made it better"


def _decided_at(a: list[int], b: list[int], threshold: float = 20.0) -> int | None:
    """First episode count at which the paired e-value reaches the threshold."""
    for i, e in enumerate(es.paired_e_process(a, b), start=1):
        if e >= threshold:
            return i
    return None


def save_demo_files(directory: Path, data: dict | None = None) -> list[Path]:
    """Write the recorded outcomes as files `cotter stats` can read."""
    data = data or load_demo_data()
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for key in ("clean", "changed"):
        path = directory / f"{key}.json"
        path.write_text(json.dumps({"successes": data[key]["outcomes"]}))
        written.append(path)
    return written
