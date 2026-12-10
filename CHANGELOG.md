# Changelog

## 0.4.0 — 2026-12-10

Cotter now answers the questions that come after "what was the success
rate", and works with LeRobot policies and eval files.

- **`cotter stats`**: statistics on evals you already ran. One file gives
  a Wilson interval, an anytime-valid interval and a check against a
  published rate (`--claim`). Two files give a comparison: exact McNemar
  with an anytime-valid e-value when the seeds are shared (`--paired`),
  Boschloo's exact test otherwise, plus a comparison of per-episode
  rewards. Reads LeRobot `eval_info.json`, JSON lists and 0/1 text files.
  `--gate` exits 1 on a significant regression.
- **`cotter plan`**: how many episodes a comparison needs, or what a given
  budget can detect.
- **`cotter lerobot`**: run a Hugging Face Hub policy through LeRobot's own
  eval loop, clean and changed on the same seeds, stopping as soon as the
  answer is clear. The change can be one of seven perturbations (state
  noise, image noise, brightness, image shift, frame drop, action noise,
  action delay), a config override or a second checkpoint. Needs
  `pip install "cotterbot[lerobot]"` and Python 3.12+. Tested with ACT on
  ALOHA and Diffusion Policy on PushT. No videos are recorded unless
  asked, which saves about 4 GB of memory per eval.
- **`cotter card`**: a resumable report card, one baseline plus a list of
  stress conditions on shared seeds, from a YAML file. The first card, for
  the public ACT transfer-cube checkpoint (3,500 episodes), is in the
  README.
- **`cotter demo`**: a tour on recorded real episodes. Works right after
  `pip install cotterbot`.
- **Smaller install.** `pip install cotterbot` is now about 100 MB and
  imports in a fraction of a second. MuJoCo, torch and Stable-Baselines3
  moved into extras: `cotterbot[all]` restores everything 0.3 installed.
  A missing extra is reported with the exact `pip install` line.
- **Python API** for all of the above: `summarize_rate`, `compare_paired`,
  `compare_unpaired`, `compare_rewards`, `episodes_needed`,
  `power_two_rates`, `check_claim`, `load_outcomes`, and
  `cotter.lerobot.evaluate` / `run_ab`. The package ships `py.typed`.
- **Removed:** the license-gated `cotter.compliance` stub and all
  paid-tier wording. Cotter is MIT and has no paid tier.

Upgrading from 0.3: if you use `cotter run`, change your install to
`pip install "cotterbot[all]"`. Nothing else changes.

## 0.3.1 — 2026-12-09

- **Installs on Python 3.12 and 3.13** (was 3.11 only), with numpy 1.26 or 2.x.
- **Fetch manipulation envs work on a fresh install again.** MuJoCo 3.12+
  breaks gymnasium-robotics 1.4.2 (`AssertionError` when the env is made),
  so MuJoCo is capped below 3.12.
- **STL specs work on Python 3.13.** rtamt's parser imports `typing.io`,
  which 3.13 removed; Cotter now shims it.
- CI runs on Python 3.11, 3.12 and 3.13.

## 0.3.0 — 2026-09-16

- **ONNX policy loader.** Load `.onnx` policies via `load_policy` (the new
  `OnnxPolicy`, backed by `onnxruntime`). Install the optional extra with
  `pip install cotterbot[onnx]`. Handles the common single-input
  Box-observation export shape, adding/stripping a batch axis
  automatically; multi-input (Dict-observation) models raise a clear error.
- **`cotter verify` command.** Check a report's integrity —
  `cotter verify report.json` recomputes the `content_sha256` and reports
  whether the report was modified; `--policy <path>` also re-hashes the
  policy against the manifest's `policy_sha256`. Exit 0 = verified, 1 =
  a check failed, 2 = missing/invalid report.
- **JUnit XML report output.** `report_junit:` in the config or
  `--report-junit` on `run`/`compare` writes a JUnit XML report (each
  category a `<testcase>`), so a Cotter run renders as native test results
  in GitHub Actions, GitLab, Jenkins, and other CI systems.
- **Markdown report output.** `report_md:` in the config or `--report-md`
  on `run`/`compare` writes a GitHub-flavored Markdown report — a
  shareable plain-text summary for PRs, issues, and wikis.
- **Action-space adversary.** A second attack surface: bounded
  perturbation of the victim's *action* (actuator noise / control-channel
  corruption), alongside the existing observation attack. Select via
  `adversarial.attack: observation | action | both`. Adds
  `run_action_adversarial_test`, `train_action_adversary`,
  `ActionPerturbationEnv`, and the action adversaries to the public API.
- **Pretrained adversary zoo + transfer attacks.** `cotter.zoo.PretrainedZoo`
  registers adversaries by **robot class** (not victim), and
  `transfer_attack` applies one to any compatible victim it never trained
  on. Enable in a config with `adversarial.pretrained: <robot-class>`;
  inspect with `cotter pretrained list` / `prune`. This is the open
  mechanism behind the pretrained-expert-per-robot-class tier.
- **Clause traceability.** A `traceability` config section maps regulatory
  clauses (EHSR / ISO / AI Act) to the checks that evidence them and
  reports each clause verified / failed / **unverified** — the auditor's
  coverage-gap view. Filed as a `traceability` report category. Public API:
  `build_traceability`.
- **`cotter diff` (safety budget).** Compare two reports and exit non-zero
  if any previously-passing check now fails — classifying every check as
  regressed / improved / added / removed across the whole battery. Public
  API: `diff_reports`.
- **Coverage sweeps.** `sweep()` samples the operating envelope with a
  low-discrepancy Sobol sequence (`scipy.stats.qmc`) and reports the metric
  per scenario plus the failure fraction and worst region — a coverage map,
  not one aggregate number. Composes with the falsification objective, is
  filed via `report.add_coverage` (new `coverage` category), and runs from
  a `coverage:` config section (observation-disturbance envelope) in
  `cotter run`.
- **Falsification search.** `falsify()` (CMA-ES via `cma`, the `[falsify]`
  extra) minimizes a scenario objective to actively hunt worst-case
  violations; `stl_scenario_objective` builds one from a policy + STL spec,
  so the search finds the scenario that most violates the spec and returns
  the counterexample. 1-D spaces use a deterministic sweep. CPU-only.
- **Signal Temporal Logic (STL) specifications.** Declare behavioral
  requirements (`always (speed <= 1.5)`, `eventually (dist <= 0.05)`) in an
  `stl` config section and get a *quantitative robustness margin* per
  rollout, filed under a new `specification` category. Signals are pulled
  from per-step info by a variable map; evaluated offline with `rtamt`
  (`pip install cotterbot[stl]`). Public API: `evaluate_stl`,
  `episode_robustness`.
- **ISO/TS 15066 power-and-force-limiting check.** A physics-grounded
  collaborative-robot safety check: per-body-region force/pressure limits
  and the collision model (`F = v·√(k·μ)`) back-solve the maximum
  permissible TCP contact speed, flagged per timestep. Configure with an
  `iso_ts_15066` section; limits (`cotter.ISO_TS_15066_LIMITS`) ship as
  editable published approximations.

## 0.2.0

**Reports**

- Free, self-contained **HTML report** — `cotter run --report-html` /
  `report_html:` in the config, or `TestReport.to_html()`. No external
  assets, no JavaScript, adapts to the viewer's light/dark theme.
- `cotter compare` now accepts `--report` (JSON), symmetric with
  `--report-html`, so a comparison can emit machine-readable evidence.

**Reproducibility (report schema v2)**

- Every report carries a **reproducibility manifest**: cotter version,
  dependency + platform versions, env id, base seed, and the policy
  artifact's sha256.
- Reports include **`content_sha256`**, a tamper-evident digest over the
  report body (excluding the timestamp and the digest itself) — a stable
  id that can be independently recomputed and verified.
- `cotter_report_version` bumped `1` → `2`. The added fields are
  additive; consumers that read the version tolerate both.

## 0.1.0

Initial PyPI release (`cotterbot`): the test engine (performance / safety
/ regression / adversarial), `cotter run` / `compare` / `list-envs` /
`zoo` CLI, JSON report, adversary zoo, and parallel rollouts.
