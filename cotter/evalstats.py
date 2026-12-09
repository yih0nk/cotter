"""Statistics on recorded evaluation outcomes: no simulator, no policy, just 0/1 episodes."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

from scipy import optimize, special, stats

from cotter.stats import clopper_pearson


def _check_counts(k: int, n: int) -> None:
    if n < 1:
        raise ValueError(f"n must be >= 1; got {n}")
    if not 0 <= k <= n:
        raise ValueError(f"require 0 <= k <= n; got k={k}, n={n}")


def _check_level(name: str, value: float) -> None:
    if not 0.0 < value < 1.0:
        raise ValueError(f"{name} must be in (0, 1); got {value}")


def wilson_interval(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    _check_counts(k, n)
    _check_level("confidence", confidence)
    z = stats.norm.ppf(0.5 + confidence / 2)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lower = 0.0 if k == 0 else max(0.0, centre - half)
    upper = 1.0 if k == n else min(1.0, centre + half)
    return lower, upper


def _log_mixture(k: int, n: int, a: float) -> float:
    # log marginal likelihood of k successes in n trials under a Beta(a, a) prior
    return float(special.betaln(a + k, a + n - k) - special.betaln(a, a))


def confidence_sequence(k: int, n: int, alpha: float = 0.05, prior: float = 0.5) -> tuple[float, float]:
    """Anytime-valid interval for a success rate: stays valid if you peek after every episode."""
    _check_counts(k, n)
    _check_level("alpha", alpha)
    if prior <= 0:
        raise ValueError(f"prior must be > 0; got {prior}")
    # Ville: {p : mixture / likelihood(p) < 1/alpha} covers the truth at all n simultaneously
    bound = _log_mixture(k, n, prior) + math.log(alpha)

    def gap(p: float) -> float:
        return special.xlogy(k, p) + special.xlog1py(n - k, -p) - bound

    mle = k / n
    eps = 1e-12
    lower = 0.0 if k == 0 or gap(eps) > 0 else float(optimize.brentq(gap, eps, max(mle, eps)))
    upper = 1.0 if k == n or gap(1 - eps) > 0 else float(optimize.brentq(gap, min(mle, 1 - eps), 1 - eps))
    return lower, upper


@dataclass
class RateSummary:
    n: int
    successes: int
    rate: float
    wilson: tuple[float, float]
    exact: tuple[float, float]
    anytime: tuple[float, float]
    confidence: float

    def to_dict(self) -> dict:
        return asdict(self)


def summarize_rate(outcomes: Sequence[bool], confidence: float = 0.95) -> RateSummary:
    """Success rate with Wilson, Clopper-Pearson and anytime-valid intervals."""
    n, k = len(outcomes), int(sum(bool(o) for o in outcomes))
    _check_counts(k, n)
    return RateSummary(
        n=n,
        successes=k,
        rate=k / n,
        wilson=wilson_interval(k, n, confidence),
        exact=clopper_pearson(k, n, confidence),
        anytime=confidence_sequence(k, n, 1 - confidence),
        confidence=confidence,
    )


def newcombe_difference(k_a: int, n_a: int, k_b: int, n_b: int, confidence: float = 0.95) -> tuple[float, float]:
    """Newcombe hybrid-score interval for rate_b - rate_a from two independent samples."""
    pa, pb = k_a / n_a, k_b / n_b
    la, ua = wilson_interval(k_a, n_a, confidence)
    lb, ub = wilson_interval(k_b, n_b, confidence)
    diff = pb - pa
    lower = diff - math.sqrt((pb - lb) ** 2 + (ua - pa) ** 2)
    upper = diff + math.sqrt((ub - pb) ** 2 + (pa - la) ** 2)
    return max(-1.0, lower), min(1.0, upper)


@dataclass
class Comparison:
    design: str
    n_a: int
    n_b: int
    rate_a: float
    rate_b: float
    difference: float
    difference_ci: tuple[float, float]
    p_value: float
    method: str
    confidence: float
    significant: bool
    a_only: int | None = None
    b_only: int | None = None
    e_value: float | None = None
    e_value_peak: float | None = None
    anytime_significant: bool | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def verdict(self) -> str:
        if not self.significant:
            return "no detectable difference"
        return "B is better" if self.difference > 0 else "A is better"


def compare_unpaired(a: Sequence[bool], b: Sequence[bool], confidence: float = 0.95) -> Comparison:
    """Compare two independent evals: Boschloo's exact test and a Newcombe interval."""
    n_a, n_b = len(a), len(b)
    k_a, k_b = int(sum(map(bool, a))), int(sum(map(bool, b)))
    _check_counts(k_a, n_a)
    _check_counts(k_b, n_b)
    table = [[k_a, n_a - k_a], [k_b, n_b - k_b]]
    if n_a * n_b <= 250_000:
        p_value, method = float(stats.boschloo_exact(table).pvalue), "boschloo_exact_two_sided"
    else:
        p_value, method = float(stats.fisher_exact(table).pvalue), "fisher_exact_two_sided"
    p_value = min(1.0, p_value)
    return Comparison(
        design="unpaired",
        n_a=n_a,
        n_b=n_b,
        rate_a=k_a / n_a,
        rate_b=k_b / n_b,
        difference=k_b / n_b - k_a / n_a,
        difference_ci=newcombe_difference(k_a, n_a, k_b, n_b, confidence),
        p_value=p_value,
        method=method,
        confidence=confidence,
        significant=p_value < 1 - confidence,
    )


def paired_e_process(a: Sequence[bool], b: Sequence[bool], prior: float = 0.5) -> list[float]:
    """E-value after each pair for H0 'A and B are equally good'; reject once it reaches 1/alpha."""
    if len(a) != len(b):
        raise ValueError(f"paired outcomes must have equal length; got {len(a)} and {len(b)}")
    a_only = b_only = 0
    history: list[float] = []
    for x, y in zip(a, b):
        a_only += bool(x) and not bool(y)
        b_only += bool(y) and not bool(x)
        m = a_only + b_only
        # Beta(prior, prior) mixture over the discordant-pair win rate, against the null 1/2
        log_e = special.betaln(prior + b_only, prior + a_only) - special.betaln(prior, prior) + m * math.log(2)
        history.append(float(math.exp(log_e)))
    return history


def compare_paired(a: Sequence[bool], b: Sequence[bool], confidence: float = 0.95) -> Comparison:
    """Compare two evals run on the same seeds: exact McNemar plus an anytime-valid e-value."""
    n = len(a)
    if n != len(b):
        raise ValueError(f"paired outcomes must have equal length; got {n} and {len(b)}")
    if n < 1:
        raise ValueError("need at least one pair")
    a_only = sum(bool(x) and not bool(y) for x, y in zip(a, b))
    b_only = sum(bool(y) and not bool(x) for x, y in zip(a, b))
    discordant = a_only + b_only
    p_value = 1.0 if discordant == 0 else float(stats.binomtest(b_only, discordant, 0.5).pvalue)
    # Bonett-Price adjusted Wald interval for a paired difference of proportions
    z = stats.norm.ppf(0.5 + confidence / 2)
    p01, p10 = (b_only + 1) / (n + 2), (a_only + 1) / (n + 2)
    centre = p01 - p10
    half = z * math.sqrt((p01 + p10 - centre * centre) / (n + 2))
    history = paired_e_process(a, b)
    alpha = 1 - confidence
    notes = []
    if discordant == 0:
        notes.append("the two policies agreed on every seed, so there is no evidence either way")
    return Comparison(
        design="paired",
        n_a=n,
        n_b=n,
        rate_a=sum(map(bool, a)) / n,
        rate_b=sum(map(bool, b)) / n,
        difference=(b_only - a_only) / n,
        difference_ci=(max(-1.0, centre - half), min(1.0, centre + half)),
        p_value=p_value,
        method="mcnemar_exact_two_sided",
        confidence=confidence,
        significant=p_value < alpha,
        a_only=int(a_only),
        b_only=int(b_only),
        e_value=history[-1],
        e_value_peak=max(history),
        anytime_significant=max(history) >= 1 / alpha,
        notes=notes,
    )


def power_two_rates(p_a: float, p_b: float, n: int, alpha: float = 0.05) -> float:
    """Approximate power of a two-sided test between two independent evals of n episodes each."""
    if n < 1:
        raise ValueError(f"n must be >= 1; got {n}")
    if p_a == p_b:
        return alpha
    z = stats.norm.ppf(1 - alpha / 2)
    pooled = (p_a + p_b) / 2
    se0 = math.sqrt(2 * pooled * (1 - pooled) / n)
    se1 = math.sqrt((p_a * (1 - p_a) + p_b * (1 - p_b)) / n)
    if se1 == 0:
        return 1.0
    return float(stats.norm.cdf((abs(p_b - p_a) - z * se0) / se1))


def episodes_needed(
    p_a: float,
    p_b: float,
    alpha: float = 0.05,
    power: float = 0.8,
    paired: bool = False,
    discordance: float | None = None,
) -> int:
    """Episodes per policy needed to tell two success rates apart."""
    for name, value in (("p_a", p_a), ("p_b", p_b)):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]; got {value}")
    _check_level("alpha", alpha)
    _check_level("power", power)
    delta = abs(p_b - p_a)
    if delta == 0:
        raise ValueError("p_a and p_b are equal; no number of episodes separates them")
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    if paired:
        # Connor (1987) sample size for McNemar's test; default assumes independent outcomes per seed
        psi = discordance if discordance is not None else p_a * (1 - p_b) + p_b * (1 - p_a)
        if psi < delta:
            raise ValueError(f"discordance {psi} cannot be smaller than the difference {delta}")
        n = (za * math.sqrt(psi) + zb * math.sqrt(max(psi - delta * delta, 0.0))) ** 2 / (delta * delta)
    else:
        pooled = (p_a + p_b) / 2
        n = (
            za * math.sqrt(2 * pooled * (1 - pooled))
            + zb * math.sqrt(p_a * (1 - p_a) + p_b * (1 - p_b))
        ) ** 2 / (delta * delta)
    return max(1, math.ceil(n))


def detectable_difference(n: int, baseline: float, alpha: float = 0.05, power: float = 0.8) -> float | None:
    """Smallest improvement over `baseline` that n episodes per policy would detect; None if out of reach."""
    if not 0.0 <= baseline < 1.0:
        raise ValueError(f"baseline must be in [0, 1); got {baseline}")
    if power_two_rates(baseline, 1.0, n, alpha) < power:
        return None
    gain = optimize.brentq(lambda d: power_two_rates(baseline, baseline + d, n, alpha) - power, 1e-9, 1 - baseline)
    return float(gain)


@dataclass
class ClaimCheck:
    observed_rate: float
    n: int
    claimed_rate: float
    claimed_n: int | None
    p_value: float
    method: str
    consistent: bool
    observed_ci: tuple[float, float]

    def to_dict(self) -> dict:
        return asdict(self)


def check_claim(
    outcomes: Sequence[bool],
    claimed_rate: float,
    claimed_n: int | None = None,
    confidence: float = 0.95,
) -> ClaimCheck:
    """Is this eval statistically consistent with a published success rate?"""
    if not 0.0 <= claimed_rate <= 1.0:
        raise ValueError(f"claimed_rate must be in [0, 1]; got {claimed_rate}")
    n, k = len(outcomes), int(sum(map(bool, outcomes)))
    _check_counts(k, n)
    if claimed_n is None:
        p_value, method = float(stats.binomtest(k, n, claimed_rate).pvalue), "binomial_exact_two_sided"
    else:
        # the published number is itself an estimate, so treat it as a second sample
        claimed_k = round(claimed_rate * claimed_n)
        table = [[k, n - k], [claimed_k, claimed_n - claimed_k]]
        if n * claimed_n <= 250_000:
            p_value, method = float(stats.boschloo_exact(table).pvalue), "boschloo_exact_two_sided"
        else:
            p_value, method = float(stats.fisher_exact(table).pvalue), "fisher_exact_two_sided"
    p_value = min(1.0, p_value)
    return ClaimCheck(
        observed_rate=k / n,
        n=n,
        claimed_rate=claimed_rate,
        claimed_n=claimed_n,
        p_value=p_value,
        method=method,
        consistent=p_value >= 1 - confidence,
        observed_ci=wilson_interval(k, n, confidence),
    )


class OutcomeFormatError(ValueError):
    """The file does not contain per-episode outcomes in a format Cotter understands."""


def _as_bools(values, where: str) -> list[bool]:
    if not isinstance(values, list) or not values:
        raise OutcomeFormatError(f"{where}: expected a non-empty list of per-episode outcomes")
    out = []
    for v in values:
        if isinstance(v, bool) or v in (0, 1):
            out.append(bool(v))
        else:
            raise OutcomeFormatError(f"{where}: outcome {v!r} is not a boolean or 0/1")
    return out


def load_outcomes(path: str | Path) -> dict[str, list[bool]]:
    """Read per-episode successes, keyed by task, from a LeRobot eval_info.json or a plain list."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"outcome file not found: {path}")
    text = path.read_text()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        tokens = text.replace(",", " ").split()
        if not tokens or any(t not in ("0", "1") for t in tokens):
            raise OutcomeFormatError(
                f"{path}: not JSON and not a list of 0/1 outcomes; expected a LeRobot "
                "eval_info.json, a JSON list, or a text file of 0s and 1s"
            ) from None
        return {"all": [t == "1" for t in tokens]}

    if isinstance(data, list):
        return {"all": _as_bools(data, str(path))}
    if isinstance(data, dict) and isinstance(data.get("per_task"), list):
        tasks: dict[str, list[bool]] = {}
        for entry in data["per_task"]:
            name = f"{entry.get('task_group', 'task')}/{entry.get('task_id', len(tasks))}"
            tasks[name] = _as_bools(entry.get("metrics", {}).get("successes"), f"{path} [{name}]")
        if tasks:
            return tasks
    if isinstance(data, dict) and isinstance(data.get("per_episode"), list):
        # older LeRobot eval_info.json layout
        return {"all": _as_bools([e.get("success") for e in data["per_episode"]], str(path))}
    if isinstance(data, dict) and "successes" in data:
        return {"all": _as_bools(data["successes"], str(path))}
    raise OutcomeFormatError(
        f"{path}: no per-episode outcomes found; expected a LeRobot eval_info.json "
        "('per_task' or 'per_episode'), a JSON list, or {'successes': [...]}"
    )


def pooled(tasks: dict[str, list[bool]]) -> list[bool]:
    """All episodes of every task, in file order."""
    return [o for outcomes in tasks.values() for o in outcomes]


def load_rewards(path: str | Path) -> dict[str, list[float]]:
    """Per-episode total reward keyed by task, when the file records it (LeRobot eval_info.json)."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict) or not isinstance(data.get("per_task"), list):
        return {}
    rewards: dict[str, list[float]] = {}
    for entry in data["per_task"]:
        values = entry.get("metrics", {}).get("sum_rewards")
        if isinstance(values, list) and values:
            name = f"{entry.get('task_group', 'task')}/{entry.get('task_id', len(rewards))}"
            rewards[name] = [float(v) for v in values]
    return rewards


@dataclass
class RewardComparison:
    design: str
    n_a: int
    n_b: int
    median_a: float
    median_b: float
    p_value: float
    method: str
    effect: float
    effect_name: str
    significant: bool

    def to_dict(self) -> dict:
        return asdict(self)


def compare_rewards(
    a: Sequence[float], b: Sequence[float], paired: bool = False, confidence: float = 0.95
) -> RewardComparison:
    """Compare per-episode rewards: Wilcoxon signed-rank if paired, Mann-Whitney U otherwise."""
    import numpy as np

    if not a or not b:
        raise ValueError("need at least one reward per eval")
    if paired:
        if len(a) != len(b):
            raise ValueError(f"paired rewards must have equal length; got {len(a)} and {len(b)}")
        diffs = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
        nonzero = diffs[diffs != 0]
        if nonzero.size == 0:
            p_value, effect = 1.0, 0.0
        else:
            p_value = float(stats.wilcoxon(nonzero).pvalue)
            ranks = stats.rankdata(np.abs(nonzero))
            # rank-biserial correlation: +1 means B always higher, -1 means A always higher
            effect = float((ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / ranks.sum())
        method, effect_name = "wilcoxon_signed_rank_two_sided", "rank_biserial"
    else:
        u = stats.mannwhitneyu(b, a, alternative="two-sided")
        p_value = float(u.pvalue)
        # probability that a random B episode beats a random A episode (ties count half)
        effect = float(u.statistic / (len(a) * len(b)))
        method, effect_name = "mann_whitney_u_two_sided", "prob_b_beats_a"
    return RewardComparison(
        design="paired" if paired else "unpaired",
        n_a=len(a),
        n_b=len(b),
        median_a=float(np.median(a)),
        median_b=float(np.median(b)),
        p_value=p_value,
        method=method,
        effect=effect,
        effect_name=effect_name,
        significant=p_value < 1 - confidence,
    )
