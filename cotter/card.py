"""Report cards: one LeRobot policy, a baseline and a list of stress conditions, all on shared seeds."""

from __future__ import annotations

import datetime
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

from cotter import evalstats as es
from cotter import lerobot as cl

GROUPS = {
    "image_noise": ("Camera noise", "Gaussian noise on every pixel, std on a 0-255 scale"),
    "brightness": ("Camera brightness", "all pixels multiplied by this factor"),
    "image_shift": ("Camera shift", "image moved right and down by this many pixels"),
    "state_noise": ("State sensor noise", "Gaussian noise on proprioception, std in the state's units"),
    "action_noise": ("Action noise", "Gaussian noise on every action, std in action units"),
    "action_delay": ("Action delay", "every action applied this many control steps late"),
    "frame_drop": ("Dropped frames", "probability that the policy sees the previous observation again"),
}


class CardConfigError(ValueError):
    """The report-card config file is invalid."""


@dataclass
class Condition:
    spec: str
    perturbation: cl.Perturbation
    overrides: list[str]

    @property
    def slug(self) -> str:
        return re.sub(r"[^A-Za-z0-9.]+", "_", self.spec).strip("_")

    @classmethod
    def parse(cls, spec: str) -> "Condition":
        """Split 'image_noise=20 policy.n_action_steps=50' into perturbations and lerobot-eval overrides."""
        tokens = spec.split()
        if not tokens:
            raise CardConfigError("empty condition")
        perturb = [t for t in tokens if t.partition("=")[0] in cl.PERTURBATIONS]
        overrides = [t for t in tokens if t not in perturb]
        bad = [t for t in overrides if "=" not in t or "." not in t.partition("=")[0]]
        if bad:
            raise CardConfigError(
                f"condition '{spec}': '{bad[0]}' is neither a perturbation ({sorted(cl.PERTURBATIONS)}) "
                "nor a lerobot-eval override like policy.n_action_steps=50"
            )
        try:
            return cls(spec=spec, perturbation=cl.Perturbation.parse(perturb), overrides=overrides)
        except ValueError as exc:
            raise CardConfigError(f"condition '{spec}': {exc}") from exc


@dataclass
class CardConfig:
    policy: str
    env: str
    task: str | None = None
    seed: int = 1000
    baseline_episodes: int = 500
    episodes: int = 200
    chunk: int = 50
    batch_size: int = 10
    device: str = "cpu"
    claim_rate: float | None = None
    claim_n: int | None = None
    conditions: list[Condition] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> "CardConfig":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"card config not found: {path}")
        raw = yaml.safe_load(path.read_text()) or {}
        if not isinstance(raw, dict):
            raise CardConfigError(f"{path}: expected a mapping at the top level")
        known = {"policy", "env", "task", "seed", "baseline_episodes", "episodes", "chunk", "batch_size",
                 "device", "claim", "conditions"}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise CardConfigError(f"{path}: unknown keys {unknown} (expected {sorted(known)})")
        for key in ("policy", "env"):
            if not raw.get(key):
                raise CardConfigError(f"{path}: '{key}' is required")
        claim = raw.get("claim") or {}
        if not isinstance(claim, dict) or set(claim) - {"rate", "n"}:
            raise CardConfigError(f"{path}: 'claim' must be a mapping with 'rate' and optionally 'n'")
        conditions = raw.get("conditions") or []
        if not isinstance(conditions, list) or not all(isinstance(c, str) for c in conditions):
            raise CardConfigError(f"{path}: 'conditions' must be a list of strings")
        parsed = [Condition.parse(c) for c in conditions]
        slugs = [c.slug for c in parsed]
        if len(set(slugs)) != len(slugs) or "baseline" in slugs:
            raise CardConfigError(f"{path}: conditions must be unique and not named 'baseline'")
        cfg = cls(
            policy=str(raw["policy"]), env=str(raw["env"]), task=raw.get("task"),
            seed=int(raw.get("seed", 1000)), baseline_episodes=int(raw.get("baseline_episodes", 500)),
            episodes=int(raw.get("episodes", 200)), chunk=int(raw.get("chunk", 50)),
            batch_size=int(raw.get("batch_size", 10)), device=str(raw.get("device", "cpu")),
            claim_rate=claim.get("rate"), claim_n=claim.get("n"), conditions=parsed,
        )
        if min(cfg.baseline_episodes, cfg.episodes, cfg.chunk, cfg.batch_size) < 1:
            raise CardConfigError(f"{path}: episode counts, chunk and batch_size must be >= 1")
        if cfg.episodes > cfg.baseline_episodes:
            raise CardConfigError(f"{path}: 'episodes' cannot exceed 'baseline_episodes' (shared seeds)")
        return cfg


def _run_one(cfg: CardConfig, out: Path, slug: str, total: int, condition: Condition | None, log) -> dict:
    path = out / f"{slug}.json"
    state: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {
        "name": slug, "policy": cfg.policy, "env": cfg.env, "task": cfg.task, "seed": cfg.seed,
        "perturbation": condition.perturbation.describe() if condition else "none",
        "overrides": condition.overrides if condition else [],
        "successes": [], "rewards": [], "seconds": 0.0,
    }
    while len(state["successes"]) < total:
        done = len(state["successes"])
        n = min(cfg.chunk, total - done)
        start = time.time()
        # episode i always gets env seed cfg.seed + i; the noise stream also depends on chunk and batch_size
        result = cl.evaluate(
            cfg.policy, cfg.env, cfg.task, n_episodes=n, seed=cfg.seed + done, batch_size=cfg.batch_size,
            device=cfg.device, perturbation=condition.perturbation if condition else None,
            overrides=condition.overrides if condition else (),
        )
        state["successes"] += [int(s) for s in result.successes]
        state["rewards"] += [r for values in result.rewards.values() for r in values]
        state["seconds"] += time.time() - start
        state["lerobot_version"] = result.lerobot_version
        path.write_text(json.dumps(state))
        log(f"[cotter] {slug}: {sum(state['successes'])}/{len(state['successes'])} of {total}")
    return state


def run_card(cfg: CardConfig, out_dir: str | Path, log: Callable[[str], None] = print) -> None:
    """Run (or resume) every condition; results are saved after each chunk."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _run_one(cfg, out, "baseline", cfg.baseline_episodes, None, log)
    for condition in cfg.conditions:
        _run_one(cfg, out, condition.slug, cfg.episodes, condition, log)


def summarize(cfg: CardConfig, out_dir: str | Path) -> dict:
    """Statistics for whatever has been run so far."""
    out = Path(out_dir)
    base_path = out / "baseline.json"
    if not base_path.exists():
        raise FileNotFoundError(f"no baseline results in {out}; run the card first")
    base = json.loads(base_path.read_text())
    b = [bool(x) for x in base["successes"]]
    if not b:
        raise FileNotFoundError(f"baseline in {out} has no episodes yet")
    s = es.summarize_rate(b)
    card: dict = {
        "status": "complete" if s.n >= cfg.baseline_episodes else "partial",
        "generated": datetime.date.today().isoformat(),
        "policy": cfg.policy,
        "env": f"{cfg.env} / {cfg.task}" if cfg.task else cfg.env,
        "lerobot_version": base.get("lerobot_version"),
        "seed": cfg.seed,
        "baseline": {
            "successes": s.successes, "n": s.n, "rate": s.rate, "ci": list(s.wilson),
            "anytime_ci": list(s.anytime), "seconds_per_episode": base["seconds"] / s.n,
            "slices_of_50": [sum(b[i:i + 50]) / 50 for i in range(0, len(b) - 49, 50)],
        },
        "claim": None,
        "conditions": [],
    }
    if cfg.claim_rate is not None:
        check = es.check_claim(b, cfg.claim_rate, cfg.claim_n)
        card["claim"] = {
            "rate": cfg.claim_rate, "n": cfg.claim_n, "p_value": check.p_value,
            "consistent": check.consistent, "method": check.method,
        }
    for condition in cfg.conditions:
        path = out / f"{condition.slug}.json"
        run = json.loads(path.read_text()) if path.exists() else {"successes": []}
        o = [bool(x) for x in run["successes"]]
        n = min(len(o), len(b))
        if n < cfg.episodes:
            card["status"] = "partial"
        if n == 0:
            continue
        r = es.summarize_rate(o[:n])
        c = es.compare_paired(b[:n], o[:n])
        key, _, value = condition.perturbation.describe().partition("=")
        single = len(condition.spec.split()) == 1 and key in GROUPS
        group, unit = GROUPS[key] if single else ("Other", "combined perturbations or lerobot-eval overrides")
        card["conditions"].append({
            "id": condition.slug, "group": group, "unit": unit, "label": value if single else condition.spec,
            "perturbation": condition.perturbation.describe(), "overrides": condition.overrides,
            "successes": r.successes, "n": r.n, "rate": r.rate, "ci": list(r.wilson),
            "baseline_rate_same_seeds": c.rate_a, "diff": c.difference, "diff_ci": list(c.difference_ci),
            "lost": c.a_only, "gained": c.b_only, "p_value": c.p_value, "e_value": c.e_value_peak,
            "decided": bool(c.anytime_significant),
            "verdict": ("worse" if c.difference < 0 else "better") if c.anytime_significant else "not decided",
        })
    return card


def render_text(card: dict) -> str:
    """Plain-text table of a summarized card."""
    b = card["baseline"]
    lines = [
        f"{card['policy']} on {card['env']} (first seed {card['seed']}, LeRobot {card['lerobot_version']})",
        f"baseline: {b['successes']}/{b['n']} = {100 * b['rate']:.1f}%  95% CI "
        f"[{100 * b['ci'][0]:.1f}%, {100 * b['ci'][1]:.1f}%]",
    ]
    slices = b.get("slices_of_50") or []
    if len(slices) >= 2:
        lines.append(
            f"  the {len(slices)} consecutive 50-episode slices of this run range from "
            f"{100 * min(slices):.0f}% to {100 * max(slices):.0f}%"
        )
    claim = card.get("claim")
    if claim:
        source = f"{100 * claim['rate']:.1f}%" + (f" over {claim['n']} episodes" if claim["n"] else "")
        verdict = "consistent with" if claim["consistent"] else "NOT consistent with"
        lines.append(f"  {verdict} the published {source} (p = {claim['p_value']:.3g})")
    if card["conditions"]:
        lines.append("")
        lines.append(f"{'condition':<34}{'success':>10}{'rate':>8}  {'change vs baseline, same seeds':<32}{'lost/gained':>12}  verdict")
        for c in card["conditions"]:
            name = c["label"] if c["group"] == "Other" else f"{c['perturbation']}"
            change = f"{100 * c['diff']:+.1f} [{100 * c['diff_ci'][0]:+.1f}, {100 * c['diff_ci'][1]:+.1f}]"
            lines.append(
                f"{name[:33]:<34}{str(c['successes']) + '/' + str(c['n']):>10}{100 * c['rate']:>7.1f}%  "
                f"{change:<32}{str(c['lost']) + '/' + str(c['gained']):>12}  {c['verdict']}"
            )
    if card["status"] == "partial":
        lines.append("")
        lines.append("partial: some runs have not finished")
    return "\n".join(lines)
