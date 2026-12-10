"""`cotter` command-line interface.

    cotter run --policy artifacts/victim.zip --config run.yaml
    cotter compare --baseline a.zip --candidate b.zip --config run.yaml

Exit codes: 0 = all executed categories passed (compare: no regression),
1 = at least one category failed (compare: regression detected),
2 = configuration/usage error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cotter import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cotter",
        description="Evaluation statistics and stress tests for robot policies.",
    )
    parser.add_argument("--version", action="version", version=f"cotter {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser(
        "run", help="run the test categories declared in a YAML config"
    )
    run.add_argument(
        "--policy", type=Path, required=True,
        help="policy under test (SB3 .zip or torch .pt)",
    )
    run.add_argument(
        "--config", type=Path, required=True,
        help="YAML config declaring test categories and parameters",
    )
    run.add_argument(
        "--env", default=None,
        help="Gymnasium env id (overrides the config's 'env')",
    )
    run.add_argument(
        "--report", type=Path, default=None,
        help="JSON report path (overrides the config's 'report')",
    )
    run.add_argument(
        "--report-html", type=Path, default=None,
        help="HTML report path (overrides the config's 'report_html')",
    )
    run.add_argument(
        "--report-junit", type=Path, default=None,
        help="JUnit XML report path (overrides the config's 'report_junit')",
    )
    run.add_argument(
        "--report-md", type=Path, default=None,
        help="Markdown report path (overrides the config's 'report_md')",
    )
    run.add_argument(
        "--quiet", action="store_true", help="suppress progress output"
    )

    compare = subparsers.add_parser(
        "compare",
        help="run only the regression test between a baseline and a candidate",
    )
    compare.add_argument("--baseline", type=Path, required=True, help="baseline policy")
    compare.add_argument("--candidate", type=Path, required=True, help="candidate policy")
    compare.add_argument(
        "--config", type=Path, required=True,
        help="YAML config supplying env, success, base_seed, and regression params",
    )
    compare.add_argument("--env", default=None, help="Gymnasium env id (overrides config)")
    compare.add_argument(
        "--report", type=Path, default=None,
        help="write a JSON report of the comparison to this path",
    )
    compare.add_argument(
        "--report-html", type=Path, default=None,
        help="write an HTML report of the comparison to this path",
    )
    compare.add_argument(
        "--report-junit", type=Path, default=None,
        help="write a JUnit XML report of the comparison to this path",
    )
    compare.add_argument(
        "--report-md", type=Path, default=None,
        help="write a Markdown report of the comparison to this path",
    )
    compare.add_argument("--quiet", action="store_true", help="suppress progress output")

    list_envs = subparsers.add_parser(
        "list-envs", help="list available Gymnasium env ids grouped by package"
    )
    list_envs.add_argument(
        "--filter", default=None, help="only show env ids containing this substring"
    )

    verify = subparsers.add_parser(
        "verify", help="check a report's content hash and (optionally) its policy hash"
    )
    verify.add_argument("report", type=Path, help="path to a JSON report")
    verify.add_argument(
        "--policy", type=Path, default=None,
        help="policy file to re-hash against the report's manifest",
    )

    diff = subparsers.add_parser(
        "diff", help="compare two reports; fail if any passing check regressed"
    )
    diff.add_argument("before", type=Path, help="baseline JSON report")
    diff.add_argument("after", type=Path, help="candidate JSON report")

    st = subparsers.add_parser(
        "stats",
        help="statistics on recorded eval outcomes (e.g. a LeRobot eval_info.json); "
        "give two files to compare two policies",
    )
    st.add_argument("a", type=Path, help="eval outcomes: LeRobot eval_info.json, JSON list, or 0/1 text")
    st.add_argument("b", type=Path, nargs="?", default=None, help="second eval to compare against the first")
    st.add_argument("--paired", action="store_true", help="both evals used the same seeds, episode for episode")
    st.add_argument("--confidence", type=float, default=0.95, help="confidence level (default 0.95)")
    st.add_argument("--claim", type=float, default=None, help="published success rate to check against, in [0, 1]")
    st.add_argument("--claim-n", type=int, default=None, help="episodes behind the published rate, if known")
    st.add_argument("--gate", action="store_true", help="exit 1 if the second eval is significantly worse")
    st.add_argument("--json", action="store_true", help="print machine-readable JSON instead of text")

    plan = subparsers.add_parser(
        "plan", help="how many eval episodes you need, or what a given number can detect"
    )
    plan.add_argument("--baseline", type=float, required=True, help="current success rate, in [0, 1]")
    plan.add_argument("--target", type=float, default=None, help="success rate you want to tell apart from the baseline")
    plan.add_argument("--episodes", type=int, default=None, help="episodes per policy you can afford")
    plan.add_argument("--alpha", type=float, default=0.05, help="false-positive rate (default 0.05)")
    plan.add_argument("--power", type=float, default=0.8, help="chance of detecting a real difference (default 0.8)")

    lr = subparsers.add_parser(
        "lerobot",
        help="evaluate a Hugging Face LeRobot policy; add a perturbation, an override or a second "
        "policy to A/B it on the same seeds",
    )
    lr.add_argument("--policy", default=None, help="Hub id or local path of the LeRobot policy")
    lr.add_argument("--env", default=None, help="LeRobot env type, e.g. aloha, pusht, libero")
    lr.add_argument("--task", default=None, help="env task, e.g. AlohaTransferCube-v0")
    lr.add_argument("--episodes", type=int, default=100, help="maximum episodes per arm (default 100)")
    lr.add_argument("--chunk", type=int, default=20, help="episodes between looks at the data (default 20)")
    lr.add_argument("--seed", type=int, default=1000, help="seed of the first episode (default 1000)")
    lr.add_argument("--batch-size", type=int, default=10, help="parallel envs per batch (default 10)")
    lr.add_argument("--device", default="cpu", help="torch device for the policy (default cpu)")
    lr.add_argument("--perturb", action="append", default=[], metavar="NAME=VALUE",
                    help="perturbation for arm B; repeatable. See --list-perturbations")
    lr.add_argument("--override", action="append", default=[], metavar="KEY=VALUE",
                    help="lerobot-eval override for arm B, e.g. policy.n_action_steps=50; repeatable")
    lr.add_argument("--compare", default=None, help="second policy to evaluate as arm B")
    lr.add_argument("--no-early-stop", action="store_true", help="always run all --episodes")
    lr.add_argument("--report", type=Path, default=None, help="write the outcomes and statistics as JSON")
    lr.add_argument("--list-perturbations", action="store_true", help="print the perturbations and exit")

    card = subparsers.add_parser(
        "card",
        help="report card for a LeRobot policy: a baseline plus stress conditions on shared seeds",
    )
    card.add_argument("config", type=Path, help="card YAML (see examples/report_card/)")
    card.add_argument("--out", type=Path, required=True, help="results directory; rerun to resume")
    card.add_argument("--summary-only", action="store_true", help="summarize existing results, run nothing")
    card.add_argument("--json", type=Path, default=None, help="also write the summary as JSON")

    demo = subparsers.add_parser(
        "demo", help="tour Cotter on recorded real episodes; nothing to install or simulate"
    )
    demo.add_argument("--save", type=Path, metavar="DIR", help="also write the recorded outcomes as files for `cotter stats`")

    zoo = subparsers.add_parser("zoo", help="inspect the cached adversary zoo")
    zoo.add_argument("--root", type=Path, default=None, help="zoo root (default ~/.cotter/zoo)")
    zoo_sub = zoo.add_subparsers(dest="zoo_command", required=True)
    zoo_list = zoo_sub.add_parser("list", help="list cached adversaries")
    zoo_list.add_argument("--env", default=None, help="filter by env id")
    zoo_sub.add_parser("prune", help="remove entries whose artifact files are missing")

    pretrained = subparsers.add_parser(
        "pretrained", help="inspect the pretrained (class-keyed) adversary zoo"
    )
    pretrained.add_argument(
        "--root", type=Path, default=None,
        help="pretrained zoo root (default ~/.cotter/pretrained)",
    )
    p_sub = pretrained.add_subparsers(dest="pretrained_command", required=True)
    p_list = p_sub.add_parser("list", help="list pretrained adversaries")
    p_list.add_argument("--robot-class", default=None, help="filter by robot class")
    p_sub.add_parser("prune", help="remove entries whose artifact files are missing")
    return parser


def cmd_run(args: argparse.Namespace) -> int:
    from cotter._deps import MissingDependencyError
    from cotter.config import ConfigError, RegressionConfig, RunConfig, load_config
    from cotter.pipeline import run_from_config
    from cotter.policy import SpaceMismatchError

    log = (lambda msg: None) if args.quiet else print
    try:
        cfg = load_config(args.config)
    except (ConfigError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.env is not None:
        cfg.env = args.env
    if args.report is not None:
        cfg.report = args.report
    if args.report_html is not None:
        cfg.report_html = args.report_html
    if args.report_junit is not None:
        cfg.report_junit = args.report_junit
    if args.report_md is not None:
        cfg.report_md = args.report_md

    try:
        report = run_from_config(args.policy, cfg, log=log)
    except (FileNotFoundError, SpaceMismatchError, ValueError, MissingDependencyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(report.summary())
    return 0 if report.overall_passed else 1


def cmd_compare(args: argparse.Namespace) -> int:
    from cotter._deps import MissingDependencyError
    from cotter.config import ConfigError, RegressionConfig, RunConfig, load_config
    from cotter.pipeline import run_from_config
    from cotter.policy import SpaceMismatchError

    log = (lambda msg: None) if args.quiet else print
    try:
        cfg = load_config(args.config)
    except (ConfigError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    # Regression-only run: keep the loaded regression params (n_pairs,
    # alpha, n_workers) but override the baseline with the CLI argument and
    # drop every other category so only the comparison executes.
    reg = cfg.regression or RegressionConfig()
    reg.baseline = args.baseline
    reg_only = RunConfig(
        env=args.env or cfg.env,
        success=cfg.success,
        algo=cfg.algo,
        base_seed=cfg.base_seed,
        regression=reg,
        report=args.report,
        report_html=args.report_html,
        report_junit=args.report_junit,
        report_md=args.report_md,
    )

    try:
        report = run_from_config(args.candidate, reg_only, log=log)
    except (FileNotFoundError, SpaceMismatchError, ValueError, MissingDependencyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(report.summary())
    regressed = any(r.passed is False for r in report.results)
    return 1 if regressed else 0


def cmd_list_envs(args: argparse.Namespace) -> int:
    from collections import defaultdict

    import gymnasium as gym

    from cotter.envs.registry import register_extension_envs

    register_extension_envs()  # make gymnasium-robotics ids visible

    groups: dict[str, set[str]] = defaultdict(set)
    for env_id, spec in gym.registry.items():
        if args.filter and args.filter.lower() not in env_id.lower():
            continue
        entry = spec.entry_point
        if isinstance(entry, str):
            package = entry.split(":", 1)[0].split(".", 1)[0]
        elif entry is not None:
            package = getattr(entry, "__module__", "unknown").split(".", 1)[0]
        else:
            package = "unknown"
        groups[package].add(env_id)

    total = sum(len(ids) for ids in groups.values())
    scope = f" matching '{args.filter}'" if args.filter else ""
    if total == 0:
        print(f"no envs{scope}")
        return 0
    print(f"{total} env id(s){scope}:")
    for package in sorted(groups):
        ids = sorted(groups[package])
        print(f"\n{package} ({len(ids)}):")
        for env_id in ids:
            print(f"  {env_id}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    from cotter.verify import load_report, verify_report

    try:
        payload = load_report(args.report)
    except FileNotFoundError:
        print(f"error: report not found: {args.report}", file=sys.stderr)
        return 2
    except (ValueError, OSError) as exc:
        print(f"error: could not read report {args.report}: {exc}", file=sys.stderr)
        return 2

    result = verify_report(payload, policy_path=args.policy)
    mark = {True: "ok  ", False: "FAIL", None: "n/a "}
    print(f"verifying {args.report}")
    for check in result.checks:
        print(f"  [{mark[check.ok]}] {check.name}: {check.detail}")
    print(f"=> {'VERIFIED' if result.ok else 'FAILED'}")
    return 0 if result.ok else 1


def cmd_diff(args: argparse.Namespace) -> int:
    from cotter.diff import diff_reports, load_report

    try:
        before = load_report(args.before)
        after = load_report(args.after)
    except FileNotFoundError as exc:
        print(f"error: report not found: {exc.filename}", file=sys.stderr)
        return 2
    except (ValueError, OSError) as exc:
        print(f"error: could not read report: {exc}", file=sys.stderr)
        return 2

    result = diff_reports(before, after)
    symbol = {
        "regressed": "regressed",
        "improved": "improved ",
        "added": "added    ",
        "removed": "removed  ",
        "unchanged": "unchanged",
    }
    print(f"diff {args.before} -> {args.after}")
    for d in result.deltas:
        if d.status != "unchanged":
            print(f"  [{symbol[d.status]}] {d.category}/{d.name}")
    print(f"=> {result.summary()}")
    return 1 if result.regressed else 0


def cmd_pretrained(args: argparse.Namespace) -> int:
    from cotter.zoo.pretrained import PretrainedZoo

    zoo = PretrainedZoo(args.root) if args.root else PretrainedZoo()

    if args.pretrained_command == "list":
        entries = zoo.entries(args.robot_class)
        scope = f" for class '{args.robot_class}'" if args.robot_class else ""
        if not entries:
            print(f"no pretrained adversaries{scope} (zoo root: {zoo.root})")
            return 0
        print(f"{len(entries)} pretrained adversar{'y' if len(entries) == 1 else 'ies'}"
              f"{scope} (zoo root: {zoo.root}):")
        for e in entries:
            missing = "" if (zoo.root / e.path).exists() else "  [MISSING ARTIFACT]"
            print(f"  {e.robot_class}  {e.env_id}  {e.attack}  eps={e.epsilon:g}  "
                  f"{e.algo}  {e.created_at}{missing}")
            print(f"      {e.path}")
        return 0

    if args.pretrained_command == "prune":
        removed = zoo.prune()
        if not removed:
            print(f"nothing to prune (zoo root: {zoo.root})")
            return 0
        print(f"pruned {len(removed)} entr{'y' if len(removed) == 1 else 'ies'} "
              f"with missing artifacts:")
        for e in removed:
            print(f"  {e.robot_class}  {e.env_id}  {e.attack}  eps={e.epsilon:g}")
        return 0

    raise AssertionError(f"unhandled pretrained command {args.pretrained_command}")  # pragma: no cover


def cmd_zoo(args: argparse.Namespace) -> int:
    from cotter.zoo import AdversaryZoo

    zoo = AdversaryZoo(args.root) if args.root else AdversaryZoo()

    if args.zoo_command == "list":
        entries = zoo.entries(args.env)
        scope = f" for env '{args.env}'" if args.env else ""
        if not entries:
            print(f"no cached adversaries{scope} (zoo root: {zoo.root})")
            return 0
        print(f"{len(entries)} cached adversar{'y' if len(entries) == 1 else 'ies'}"
              f"{scope} (zoo root: {zoo.root}):")
        for e in entries:
            missing = "" if (zoo.root / e.path).exists() else "  [MISSING ARTIFACT]"
            print(f"  {e.env_id}  eps={e.epsilon:g}  victim={e.victim_hash}  "
                  f"{e.algo}  {e.created_at}{missing}")
            print(f"      {e.path}")
        return 0

    if args.zoo_command == "prune":
        removed = zoo.prune()
        if not removed:
            print(f"nothing to prune (zoo root: {zoo.root})")
            return 0
        print(f"pruned {len(removed)} entr{'y' if len(removed) == 1 else 'ies'} "
              f"with missing artifacts:")
        for e in removed:
            print(f"  {e.env_id}  eps={e.epsilon:g}  victim={e.victim_hash}")
        return 0

    raise AssertionError(f"unhandled zoo command {args.zoo_command}")  # pragma: no cover


_METHOD_NAMES = {
    "mcnemar_exact_two_sided": "exact McNemar test",
    "boschloo_exact_two_sided": "Boschloo's exact test",
    "fisher_exact_two_sided": "Fisher's exact test",
    "wilcoxon_signed_rank_two_sided": "Wilcoxon signed-rank test",
    "mann_whitney_u_two_sided": "Mann-Whitney U test",
}


def _method(name: str) -> str:
    return _METHOD_NAMES.get(name, name.replace("_", " "))


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _interval(ci: tuple[float, float]) -> str:
    return f"[{_pct(ci[0])}, {_pct(ci[1])}]"


def cmd_lerobot(args: argparse.Namespace) -> int:
    import json

    from cotter import evalstats as es
    from cotter import lerobot as cl

    if args.list_perturbations:
        for name, text in cl.PERTURBATIONS.items():
            print(f"{name:14s} {text}")
        return 0
    if not args.policy or not args.env:
        print("error: --policy and --env are required", file=sys.stderr)
        return 2
    try:
        perturbation = cl.Perturbation.parse(args.perturb)
        result = cl.run_ab(
            args.policy, args.env, args.task,
            max_episodes=args.episodes, chunk=args.chunk, seed=args.seed,
            batch_size=args.batch_size, device=args.device,
            perturbation=perturbation, overrides=args.override, compare_policy=args.compare,
            stop_when_decided=not args.no_early_stop,
        )
    except (ImportError, ValueError) as exc:
        # LeRobot names the extra a policy needs, e.g. lerobot[diffusion]
        print(f"error: {exc}", file=sys.stderr)
        return 2

    out: dict = {"run": result.to_dict()}
    a = es.summarize_rate(result.a.successes)
    print(f"A  {result.label_a}")
    print(f"   {a.successes}/{a.n} = {_pct(a.rate)}  95% CI {_interval(a.wilson)}")
    exit_code = 0
    if result.b is not None:
        b = es.summarize_rate(result.b.successes)
        c = es.compare_paired(result.a.successes, result.b.successes)
        out["comparison"] = c.to_dict()
        print(f"B  {result.label_b}")
        print(f"   {b.successes}/{b.n} = {_pct(b.rate)}  95% CI {_interval(b.wilson)}")
        print(
            f"B - A = {100 * c.difference:+.1f} points, 95% CI "
            f"[{100 * c.difference_ci[0]:+.1f}, {100 * c.difference_ci[1]:+.1f}] on {c.n_a} shared seeds"
        )
        print(f"seeds only A solved: {c.a_only}, only B solved: {c.b_only}, e-value {c.e_value_peak:.3g}")
        decided = c.anytime_significant
        if result.stopped_early:
            print(f"stopped after {result.episodes} of {args.episodes} episodes: the answer was already clear")
        if decided:
            print(f"=> {'B is better' if c.difference > 0 else 'A is better'}")
            exit_code = 1 if c.difference < 0 else 0
        else:
            print("=> no detectable difference")
            if c.rate_a != c.rate_b:
                need = es.episodes_needed(c.rate_a, c.rate_b)
                print(f"   to confirm a gap this size you would need about {need} episodes per arm")
    else:
        out["summary"] = a.to_dict()
        print(f"   anytime-valid interval {_interval(a.anytime)}")
    if args.report:
        args.report.write_text(json.dumps(out, indent=2))
        print(f"report written to {args.report}")
    return exit_code


def cmd_card(args: argparse.Namespace) -> int:
    import json

    from cotter import card as cc
    from cotter import lerobot as cl

    try:
        cfg = cc.CardConfig.load(args.config)
        if not args.summary_only:
            cc.run_card(cfg, args.out)
        summary = cc.summarize(cfg, args.out)
    except (FileNotFoundError, ValueError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(cc.render_text(summary))
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2))
        print(f"summary written to {args.json}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from cotter import demo

    print(demo.render_demo())
    if args.save:
        paths = demo.save_demo_files(args.save)
        print(f"\nwrote {paths[0]} and {paths[1]}; try: cotter stats {paths[0]} {paths[1]} --paired")
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    from cotter import evalstats as es

    if (args.target is None) == (args.episodes is None):
        print("error: give exactly one of --target or --episodes", file=sys.stderr)
        return 2
    try:
        if args.target is not None:
            n = es.episodes_needed(args.baseline, args.target, args.alpha, args.power)
            print(
                f"To tell {_pct(args.baseline)} from {_pct(args.target)} you need about {n} episodes "
                f"per policy ({100 * args.power:g}% power, {100 * args.alpha:g}% false-positive rate)."
            )
            for common in (20, 50, 100):
                if common < n:
                    chance = es.power_two_rates(args.baseline, args.target, common, args.alpha)
                    print(f"  with {common} episodes each you would detect it {_pct(chance)} of the time")
        else:
            es._check_level("alpha", args.alpha)
            es._check_level("power", args.power)
            gain = es.detectable_difference(args.episodes, args.baseline, args.alpha, args.power)
            lo, hi = es.wilson_interval(round(args.baseline * args.episodes), args.episodes, 1 - args.alpha)
            print(
                f"A success rate of {_pct(args.baseline)} measured over {args.episodes} episodes "
                f"has a {100 * (1 - args.alpha):g}% interval of about {_interval((lo, hi))}."
            )
            if gain is None:
                print(f"{args.episodes} episodes per policy cannot reliably detect any improvement over {_pct(args.baseline)}.")
            else:
                print(
                    f"Comparing two policies at {args.episodes} episodes each, the smallest improvement "
                    f"you would reliably detect is about {100 * gain:.1f} points."
                )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    import json

    from cotter import evalstats as es

    conf = args.confidence
    try:
        tasks_a = es.load_outcomes(args.a)
        tasks_b = es.load_outcomes(args.b) if args.b else None
        if not 0.0 < conf < 1.0:
            raise ValueError(f"--confidence must be in (0, 1); got {conf}")
        if args.claim is not None and args.b:
            raise ValueError("--claim checks a single eval; drop the second file")
        if args.claim is None and args.claim_n is not None:
            raise ValueError("--claim-n needs --claim")
        if (args.paired or args.gate) and not args.b:
            raise ValueError("--paired and --gate need two eval files")
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    level = f"{100 * conf:g}%"
    out: dict = {"confidence": conf}
    lines: list[str] = []
    exit_code = 0

    if tasks_b is None:
        groups = dict(tasks_a)
        if len(groups) > 1:
            groups["all tasks"] = es.pooled(tasks_a)
        out["tasks"] = {}
        for name, outcomes in groups.items():
            s = es.summarize_rate(outcomes, conf)
            out["tasks"][name] = s.to_dict()
            lines.append(f"{name}: {s.successes}/{s.n} = {_pct(s.rate)}  {level} CI {_interval(s.wilson)}")
            lines.append(f"  if you peeked while it ran, use the anytime-valid interval {_interval(s.anytime)}")
        everything = es.pooled(tasks_a)
        s = es.summarize_rate(everything, conf)
        if s.rate < 1.0:
            gain = es.detectable_difference(s.n, s.rate, 1 - conf)
            out["detectable_gain"] = gain
            if gain is None:
                lines.append(f"{s.n} episodes per policy cannot reliably detect any improvement over {_pct(s.rate)}.")
            else:
                lines.append(
                    f"With {s.n} episodes per policy, the smallest improvement you would reliably "
                    f"detect over {_pct(s.rate)} is about {100 * gain:.1f} points (80% power)."
                )
        if args.claim is not None:
            try:
                check = es.check_claim(everything, args.claim, args.claim_n, conf)
            except ValueError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
            out["claim"] = check.to_dict()
            source = f"{_pct(args.claim)}" + (f" over {args.claim_n} episodes" if args.claim_n else "")
            verdict = "consistent with" if check.consistent else "NOT consistent with"
            lines.append(f"This eval is {verdict} the published {source} (p = {check.p_value:.3g}).")
            exit_code = 0 if check.consistent else 1
    else:
        common = [name for name in tasks_a if name in tasks_b]
        if not common:
            if len(tasks_a) == 1 and len(tasks_b) == 1:
                pairs = {"all": (es.pooled(tasks_a), es.pooled(tasks_b))}
            else:
                print("error: the two files share no task names", file=sys.stderr)
                return 2
        else:
            pairs = {name: (tasks_a[name], tasks_b[name]) for name in common}
            if len(common) > 1:
                pairs["all tasks"] = (
                    [o for n in common for o in tasks_a[n]],
                    [o for n in common for o in tasks_b[n]],
                )
        out["comparisons"] = {}
        worse = False
        rewards_a, rewards_b = es.load_rewards(args.a), es.load_rewards(args.b)
        for name, (a, b) in pairs.items():
            try:
                c = es.compare_paired(a, b, conf) if args.paired else es.compare_unpaired(a, b, conf)
            except ValueError as exc:
                print(f"error: {name}: {exc}", file=sys.stderr)
                return 2
            out["comparisons"][name] = c.to_dict()
            lines.append(f"{name}: A {_pct(c.rate_a)} (n={c.n_a})  vs  B {_pct(c.rate_b)} (n={c.n_b})")
            lines.append(
                f"  B - A = {100 * c.difference:+.1f} points, {level} CI "
                f"[{100 * c.difference_ci[0]:+.1f}, {100 * c.difference_ci[1]:+.1f}], p = {c.p_value:.3g} ({_method(c.method)})"
            )
            if c.design == "paired":
                lines.append(
                    f"  seeds only A solved: {c.a_only}, only B solved: {c.b_only}; "
                    f"anytime-valid e-value peaked at {c.e_value_peak:.3g} (reject at {1 / (1 - conf):g})"
                )
            lines.append(f"  => {c.verdict}")
            if name in rewards_a and name in rewards_b:
                try:
                    r = es.compare_rewards(rewards_a[name], rewards_b[name], args.paired, conf)
                except ValueError:
                    r = None
                if r is not None:
                    out["comparisons"][name]["reward"] = r.to_dict()
                    lines.append(
                        f"  episode reward: median {r.median_a:g} -> {r.median_b:g}, "
                        f"p = {r.p_value:.3g} ({_method(r.method)})"
                    )
            for note in c.notes:
                lines.append(f"  note: {note}")
            if not c.significant and c.rate_a != c.rate_b:
                need = es.episodes_needed(c.rate_a, c.rate_b, 1 - conf)
                lines.append(
                    f"  if the true rates were {_pct(c.rate_a)} and {_pct(c.rate_b)}, "
                    f"you would need about {need} episodes per policy to show it"
                )
            if name == list(pairs)[-1] and c.significant and c.difference < 0:
                worse = True
        if args.gate and worse:
            exit_code = 1

    print(json.dumps(out, indent=2) if args.json else "\n".join(lines))
    return exit_code


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "stats":
        return cmd_stats(args)
    if args.command == "plan":
        return cmd_plan(args)
    if args.command == "demo":
        return cmd_demo(args)
    if args.command == "card":
        return cmd_card(args)
    if args.command == "lerobot":
        return cmd_lerobot(args)
    if args.command == "run":
        return cmd_run(args)
    if args.command == "compare":
        return cmd_compare(args)
    if args.command == "verify":
        return cmd_verify(args)
    if args.command == "diff":
        return cmd_diff(args)
    if args.command == "zoo":
        return cmd_zoo(args)
    if args.command == "pretrained":
        return cmd_pretrained(args)
    if args.command == "list-envs":
        return cmd_list_envs(args)
    raise AssertionError(f"unhandled command {args.command}")  # pragma: no cover


if __name__ == "__main__":
    sys.exit(main())
