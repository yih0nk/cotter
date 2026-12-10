# Cotter

**Find out whether your robot policy actually got better, and how many rollouts it takes to know.**

[![ci](https://github.com/yih0nk/cotter/actions/workflows/ci.yml/badge.svg)](https://github.com/yih0nk/cotter/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/cotterbot.svg)](https://pypi.org/project/cotterbot/)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Robot policies are usually compared on 20 to 50 episodes. That is rarely
enough. With 50 episodes per policy, a real jump from 80% to 90% success
shows up as statistically significant only 29% of the time. The rest of
the time you ship the wrong checkpoint or write up noise.

I reran one public LeRobot checkpoint 500 times. Cut into ten separate
50-episode evals, the same policy scores anywhere from 76% to 92%.

![cotter demo](https://raw.githubusercontent.com/yih0nk/cotter/main/assets/demo.gif)

## Try it in a minute

No simulator, no GPU, no checkpoint download. The demo runs on 500
recorded episodes of `lerobot/act_aloha_sim_transfer_cube_human`:

```
$ pip install cotterbot
$ cotter demo
Cotter demo. Everything below is computed from recorded episodes, nothing is simulated now.
Policy: lerobot/act_aloha_sim_transfer_cube_human
Task:   AlohaTransferCube-v0 (LeRobot 0.7.0, seeds 1000 onward, laptop CPU, December 2026)

1. What is one eval worth?
   first 50 episodes   39/50  = 78.0%   95% CI [64.8%, 87.2%]   (22 points wide)
   all 500 episodes   418/500 = 83.6%   95% CI [80.1%, 86.6%]   (6 points wide)
   Cut into 10 separate 50-episode evals, the same policy scores anywhere from 76% to 92%.
   At 50 episodes each, two policies must differ by about 16 points to reliably tell them apart.

2. Did a change make it worse? (camera noise, sd 20 on a 0-255 scale, same 200 seeds)
   clean 81.5%  ->  changed 38.5%
   difference -43.0 points, 95% CI [-51.4, -33.7], p = 1.66e-16 (exact McNemar test)
   seeds only the clean run solved: 102, only the changed run solved: 16
   anytime-valid e-value 1.11e+14 (decided at 20)
   => the change made it worse
   The e-value crossed 20 after 43 episodes, so the run could have stopped there.

3. How many episodes does the next comparison need?
   To tell 83.6% from 88.6%: about 751 episodes per policy (80% power).
   With 50 each you would catch that improvement 10.7% of the time.

Try it on your own results:
   cotter stats path/to/eval_info.json                  one eval
   cotter stats old.json new.json --paired              two evals on the same seeds
   cotter plan --baseline 0.8 --target 0.9              plan the next one
   pip install "cotterbot[lerobot]"                     then: cotter lerobot --help
```

## What it answers

Cotter is a command-line tool for the questions that come after "what
was the success rate":

| Question | Command |
|---|---|
| How many episodes do I need? | `cotter plan` |
| Is checkpoint B really better than A? | `cotter stats` |
| How much does it drop when the camera or the actuators misbehave? | `cotter lerobot` |
| What does the whole picture look like for one checkpoint? | `cotter card` |
| Can I see it work first? | `cotter demo` |

It works with [LeRobot](https://github.com/huggingface/lerobot) policies
straight from the Hugging Face Hub and with eval results you already
have. It runs on a laptop CPU. MIT license, no paid tier.

## Install

```sh
pip install cotterbot                # planning and statistics, about 100 MB
pip install "cotterbot[lerobot]"     # + run LeRobot policies (needs Python 3.12+)
pip install "cotterbot[all]"         # + the MuJoCo test battery for SB3 / TorchScript / ONNX policies
```

The package is `cotterbot` on PyPI because `cotter` was taken. The
command and the import are both `cotter`. Python 3.11, 3.12 and 3.13.

## 1. Plan: how many episodes do I need?

```
$ cotter plan --baseline 0.83 --target 0.88
To tell 83.0% from 88.0% you need about 778 episodes per policy (80% power, 5% false-positive rate).
  with 20 episodes each you would detect it 6.5% of the time
  with 50 episodes each you would detect it 10.5% of the time
  with 100 episodes each you would detect it 16.9% of the time
```

Or ask what a budget buys you:

```
$ cotter plan --baseline 0.8 --episodes 50
A success rate of 80.0% measured over 50 episodes has a 95% interval of about [67.0%, 88.8%].
Comparing two policies at 50 episodes each, the smallest improvement you would reliably detect is about 17.5 points.
```

## 2. Stats: compare evals you already ran

`lerobot-eval` writes an `eval_info.json` with every episode's outcome.
Point Cotter at one to see what the number is worth, and check it
against a published figure:

```
$ cotter stats evals/chunk100/eval_info.json --claim 0.83 --claim-n 500
AlohaTransferCube-v0/0: 82/100 = 82.0%  95% CI [73.3%, 88.3%]
  if you peeked while it ran, use the anytime-valid interval [67.2%, 92.3%]
With 100 episodes per policy, the smallest improvement you would reliably detect over 82.0% is about 12.6 points (80% power).
This eval is consistent with the published 83.0% over 500 episodes (p = 0.823).
```

Point it at two to compare them. This is a real question about the
public ACT transfer-cube checkpoint: does replanning every 50 steps
instead of every 100 help? Both evals used the same 100 seeds, so
`--paired` applies:

```
$ cotter stats evals/chunk100/eval_info.json evals/chunk50/eval_info.json --paired
AlohaTransferCube-v0/0: A 82.0% (n=100)  vs  B 72.0% (n=100)
  B - A = -10.0 points, 95% CI [-19.8, +0.2], p = 0.0755 (exact McNemar test)
  seeds only A solved: 18, only B solved: 8; anytime-valid e-value peaked at 1.11 (reject at 20)
  => no detectable difference
  episode reward: median 265 -> 248.5, p = 0.0651 (Wilcoxon signed-rank test)
  if the true rates were 82.0% and 72.0%, you would need about 277 episodes per policy to show it
```

Replanning more often looks 10 points worse, and 100 episodes cannot
confirm it. Cotter says so and tells you how many episodes would.

Shared seeds are worth a lot when a change barely moves behaviour. In
the report card below, dropping 10% of camera frames flipped only 2 of
200 seeds, so the paired interval on the difference is -2.9 to +0.9
points. Treated as two independent evals, the same data gives -8.7 to
+6.7.

What it does:

- **One eval.** Wilson interval, plus an anytime-valid interval to use if
  you watched the number while it ran and stopped when you liked it.
- **Two evals, same seeds (`--paired`).** Exact McNemar test on the seeds
  where the two policies disagree, an interval on the difference, and an
  e-value you are allowed to check after every episode.
- **Two evals, different seeds.** Boschloo's exact test and a Newcombe
  interval on the difference.
- **Rewards.** If the files carry per-episode rewards, they are compared
  too (Wilcoxon signed-rank or Mann-Whitney), which catches differences
  that success/failure alone hides.
- `--gate` exits 1 when the second eval is significantly worse, for CI.
  `--json` prints everything as JSON.

It also reads a JSON list or a text file of 0s and 1s, so it works with
results from any simulator or from a real robot.

## 3. Stress-test a LeRobot checkpoint

`cotter lerobot` runs a Hub checkpoint through LeRobot's own eval loop,
clean and perturbed on the same seeds, and stops as soon as the answer
is clear:

```
$ cotter lerobot --policy lerobot/act_aloha_sim_transfer_cube_human \
    --env aloha --task AlohaTransferCube-v0 --perturb image_noise=20
[cotter] 20 episodes: A 13/20, B 10/20, e-value 1 (decided at 20)
[cotter] 40 episodes: A 30/40, B 16/40, e-value 12.5 (decided at 20)
[cotter] 60 episodes: A 47/60, B 22/60, e-value 2.67e+03 (decided at 20)
A  lerobot/act_aloha_sim_transfer_cube_human
   47/60 = 78.3%  95% CI [66.4%, 86.9%]
B  perturbed (image_noise=20)
   22/60 = 36.7%  95% CI [25.6%, 49.3%]
B - A = -41.7 points, 95% CI [-56.7, -23.9] on 60 shared seeds
seeds only A solved: 30, only B solved: 5, e-value 2.67e+03
stopped after 60 of 100 episodes: the answer was already clear
=> A is better
```

Arm B can be a perturbation (`--perturb`), a different setting
(`--override policy.n_action_steps=50`) or another checkpoint
(`--compare other/policy`). The perturbations:

```
$ cotter lerobot --list-perturbations
state_noise    Gaussian noise (std, in the state's own units) added to proprioceptive observations
image_noise    Gaussian noise (std, 0-255 scale) added to every camera pixel
brightness     camera brightness multiplier (1.0 = unchanged)
image_shift    shift every camera image right and down by this many pixels
frame_drop     probability that the policy sees the previous observation again
action_noise   Gaussian noise (std, in action units) added to every action
action_delay   number of control steps each action is delayed by
```

The run above stopped itself after 60 of its 100 episodes. Stopping
early is safe here because the rule uses an anytime-valid e-value, which
keeps its error rate however often it is checked. The exit code is 1
when arm B is worse, so the same command works as a CI check.

Tested with ACT on ALOHA transfer cube and Diffusion Policy on PushT. ACT
runs at about 5 seconds per episode on a laptop CPU; Diffusion Policy is
closer to 100. Other LeRobot environments should work the same way, and
if one does not, please open an issue.

## 4. Report card

`cotter card` runs a baseline and a list of stress conditions on shared
seeds, saves after every chunk so you can stop and resume, and prints
one table. This is the public ACT transfer-cube checkpoint, 3,500
episodes on an Apple M5 laptop CPU with
[`examples/report_card/act_transfer_cube.yaml`](examples/report_card/act_transfer_cube.yaml):

```
$ cotter card examples/report_card/act_transfer_cube.yaml --out results/act_transfer_cube
lerobot/act_aloha_sim_transfer_cube_human on aloha / AlohaTransferCube-v0 (first seed 1000, LeRobot 0.7.0)
baseline: 418/500 = 83.6%  95% CI [80.1%, 86.6%]
  the 10 consecutive 50-episode slices of this run range from 76% to 92%
  consistent with the published 83.0% over 500 episodes (p = 0.808)

condition                            success    rate  change vs baseline, same seeds   lost/gained  verdict
image_noise=5                        171/200   85.5%  +4.0 [-1.5, +9.4]                      11/19  not decided
image_noise=10                       162/200   81.0%  -0.5 [-6.9, +5.9]                      21/20  not decided
image_noise=15                       131/200   65.5%  -16.0 [-24.2, -7.4]                    55/23  worse
image_noise=20                        77/200   38.5%  -43.0 [-51.4, -33.7]                  102/16  worse
image_noise=40                         0/200    0.0%  -81.5 [-86.3, -75.1]                   163/0  worse
brightness=0.7                       162/200   81.0%  -0.5 [-5.3, +4.4]                      12/11  not decided
brightness=1.3                       156/200   78.0%  -3.5 [-8.8, +1.9]                      18/11  not decided
image_shift=4                        152/200   76.0%  -5.5 [-12.9, +2.0]                     34/23  not decided
image_shift=8                        145/200   72.5%  -9.0 [-16.5, -1.4]                     39/21  not decided
action_delay=1                       161/200   80.5%  -1.0 [-3.7, +1.8]                        4/2  not decided
action_delay=2                       165/200   82.5%  +1.0 [-2.9, +4.9]                        6/8  not decided
state_noise=0.02                     138/200   69.0%  -12.5 [-19.8, -5.0]                    42/17  worse
state_noise=0.05                      79/200   39.5%  -42.0 [-50.1, -33.1]                   97/13  worse
frame_drop=0.1                       161/200   80.5%  -1.0 [-2.9, +0.9]                        2/0  not decided
action_noise=0.02                     95/200   47.5%  -34.0 [-41.5, -25.8]                    77/9  worse
```

What it found: the checkpoint reproduces its model card. Camera noise
does nothing up to a standard deviation of 10, costs 16 points at 15 and
43 at 20. One degree of noise on the joint readings costs 12 points.
Action delay and dropped frames cost nothing detectable. This is one
checkpoint on one simulated task, so read it as a map of where this
policy is fragile.

"lost/gained" counts seeds the clean policy solved and the perturbed one
did not, and the reverse. A verdict is given only when the e-value
reaches 20; otherwise it says "not decided", which means "run more
episodes", not "no effect".

## The statistics, briefly

- **Wilson and Clopper-Pearson intervals** for a single success rate.
- **Anytime-valid interval** (a confidence sequence from a Beta-mixture
  likelihood ratio and Ville's inequality). It covers the true rate at
  every episode count at once, so stopping early cannot break it. The
  price is a wider interval.
- **Paired comparison.** When two policies run on the same seeds, only
  the seeds where they disagree carry information. Cotter tests whether
  those split 50/50 (exact McNemar) and tracks a mixture e-value whose
  running maximum can be compared to 1/alpha at any time.
- **Sample size and power** use the standard two-proportion formulas
  (and Connor's formula for paired designs).
- The error rates quoted in this README are checked by simulation in
  [`tests/test_evalstats.py`](tests/test_evalstats.py): interval coverage,
  false-positive rates of both exact tests and of the early-stopping
  rule, and the power the planner promises.

From Python:

```python
from cotter import compare_paired, episodes_needed, load_outcomes, summarize_rate

a = load_outcomes("old/eval_info.json")["AlohaTransferCube-v0/0"]
b = load_outcomes("new/eval_info.json")["AlohaTransferCube-v0/0"]
print(summarize_rate(a).wilson)          # 95% interval for A
print(compare_paired(a, b).verdict)      # "B is better", "A is better" or "no detectable difference"
print(episodes_needed(0.83, 0.88))       # 778
```

## Also in the box: a test battery for policies you train

`cotter run` takes a Stable-Baselines3 `.zip`, a TorchScript `.pt` or an
ONNX model and a YAML file, runs it in a Gymnasium/MuJoCo environment
and returns pass/fail per category with exit codes, JSON, HTML, JUnit
and Markdown reports. Install with `pip install "cotterbot[all]"`.

| Category | Question | Method |
|---|---|---|
| Performance | Does it succeed at the task? | Wald's sequential probability ratio test, stops when decided |
| Safety | Does it ever exceed a hard limit? | Per-step checks on joint velocity, actuator force and contact, including an ISO/TS 15066 contact-speed check |
| Regression | Did the new version get worse? | Matched pairs on shared seeds, exact McNemar and Wilcoxon |
| Adversarial | How bad is the worst case? | A PPO adversary that perturbs observations or actions within a budget, with a random-noise baseline |
| Specification | Does it meet a stated requirement? | Signal temporal logic with quantitative robustness |
| Search | Where is the failure? | CMA-ES falsification and Sobol coverage sweeps |

There is a [GitHub Action](https://github.com/yih0nk/cotter-action) that
runs it on every pull request and posts the report as a comment.

<details>
<summary><b>Full reference for the test battery</b> (config, every category, reports, examples)</summary>

### Quickstart

Declare the test battery in YAML and point `cotter run` at a policy:

```sh
cotter run \
    --policy artifacts/victim_ppo_inverted_pendulum.zip \
    --config examples/inverted_pendulum.yaml
```

Exit code 0 means every declared category passed; 1 means at least one
failed; 2 means a config/usage error. Real captured output from the
command above (2026-07-07, seed 0 — trial-by-trial progress lines
elided):

```
[cotter] loaded policy 'victim_ppo_inverted_pendulum' onto InvertedPendulum-v5
[cotter] performance: SPRT p0=0.8 p1=0.95 n_max=50
[cotter]   => PASS after 18 trials
[cotter] safety: 4 limit(s) over 20 episodes
[cotter]   worst |cotter/joint_velocities| = 0.6789 (limit 5.0)
[cotter]   worst |cotter/actuator_forces| = 0.9062 (limit 2.5)
[cotter]   worst |cotter/contact_count| = 0.0000 (limit 0.5)
[cotter]   worst |cotter/contact_forces| = 0.0000 (limit 1.0)
[cotter]   => PASS
[cotter] regression: vs baseline .../victim_ppo_inverted_pendulum.zip on 30 paired seeds
[cotter]   => McNemar NO_REGRESSION (p=1), Wilcoxon NO_REGRESSION (p=1)
[cotter] adversarial: eps=0.07 over 20 episodes
[cotter]   random baseline: 100% clean -> 100% perturbed
[cotter]   ppo adversary: 100% clean -> 0% perturbed
[cotter] JSON report written to .../artifacts/cli_report.json
...
OVERALL: FAIL (1 failing, 5 passing, 0 informational)
```

(The FAIL is the learned-adversary category doing its job; the config's
regression section compares the victim against itself as a sanity check,
hence p = 1.) The config file schema is documented in
[`examples/inverted_pendulum.yaml`](examples/inverted_pendulum.yaml) and
`cotter/config.py`. Every reported success rate carries a Clopper-Pearson
confidence interval (SPRT and adversarial results), and regression
results carry an effect size — the discordant-pair odds ratio for
McNemar, the rank-biserial correlation for Wilcoxon.

##### Adversarial attack surface

The adversarial category attacks either surface, set by
`adversarial.attack`:

- `observation` (default) — perturb what the victim *sees* (sensor noise,
  calibration drift).
- `action` — perturb what the victim *does* (actuator noise, control-channel
  corruption), clipped back into the action space.
- `both` — run both; the report carries distinct `action_*` entries.

Each surface runs a guaranteed random baseline and, when `train: true`, a
PPO adversary trained against the frozen victim.

#### Specifications (Signal Temporal Logic)

Beyond the fixed categories, declare behavioral requirements in **Signal
Temporal Logic** and Cotter scores each rollout by *quantitative
robustness* — a signed margin (positive = satisfied, negative = violated,
and by how much), not just pass/fail. Requires the `stl` extra
(`pip install cotterbot[stl]`):

```yaml
stl:
  n_episodes: 20
  variables:
    speed: cotter/tcp_speed                          # scalar info key
    jv0:   {key: cotter/joint_velocities, index: 0}  # a vector component
  threshold: 0.0            # min robustness required to pass (0 = the STL boundary)
  specs:
    - name: speed_cap
      formula: "always (speed <= 1.5)"
    - name: settles
      formula: "eventually (speed <= 0.1)"
```

Each spec becomes a `specification`-category result reporting the worst
(minimum) episode robustness. Signals are pulled from the per-step `info`
dict by the `variables` map. STL operators (`always`, `eventually`,
`until`, bounded `[a,b]`) are evaluated offline with
[`rtamt`](https://github.com/nickovic/rtamt).

#### Falsification (active worst-case search)

The categories above *sample* scenarios; falsification *searches* for the
worst one. Point CMA-ES at an STL-robustness objective and it hunts the
initial condition / disturbance / parameter vector that most violates a
spec — returning the concrete counterexample. Requires the `falsify`
extra (`pip install cotterbot[falsify]`); a Python-API feature, since the
scenario→env mapping is code:

```python
import cotter

# how a scenario vector configures the env (masses, frictions, disturbance...)
def apply_scenario(env, params):
    env.unwrapped.model.body_mass[1] = params[0]      # e.g. sweep a link mass

objective = cotter.stl_scenario_objective(
    policy, env_factory, apply_scenario,
    formula="always (tcp_speed <= 1.5)",
    variables={"tcp_speed": {"key": "cotter/tcp_speed"}},
)
result = cotter.falsify(objective, lower=[0.5], upper=[5.0], max_evaluations=200)
if result.falsified:
    print("counterexample scenario:", result.best_params)
```

`falsify` minimizes the objective and reports whether it dropped below the
threshold (0 = a spec violation). Derivative-free and CPU-only — each
evaluation is one rollout; 1-D spaces use a deterministic sweep, higher
dimensions use CMA-ES.

#### Coverage sweeps (operating-envelope coverage)

A green report shouldn't be able to hide untested regions. Coverage
sweeps the scenario space with a low-discrepancy **Sobol** sequence and
reports the metric *as a function of the scenario* — the failure fraction
and worst region, not one aggregate number. Same `objective` as
falsification (sweep it here, search it there), CPU-only, no extra:

```python
import cotter

result = cotter.sweep(
    objective,                       # e.g. cotter.stl_scenario_objective(...)
    lower=[0.5, 0.0], upper=[5.0, 1.0],   # the operating envelope
    n_scenarios=64,
)
print(result.summary())              # "covered 64 scenarios, 7 below threshold (11% failure region) ..."
for o in result.outcomes:            # every (scenario, value, pass/fail) — a coverage map
    ...
```

A coverage map shows which part of the operating envelope was actually
tested, and where in it the policy fails.

For the common case — coverage across the **observation-disturbance**
envelope — a `coverage` config section runs it as part of `cotter run`
(no code), sweeping a constant observation offset in the L∞ box and
reporting a `coverage`-category result:

```yaml
coverage:
  epsilon: 0.1          # L∞ budget on the observation offset
  n_scenarios: 32
  n_episodes: 10
  min_success_rate: 0.8  # a scenario fails below this
```

#### ISO/TS 15066 power-and-force-limiting (PFL)

Collaborative-robot safety comes down to a concrete numeric question: at
its speed, would a contact exceed the human injury threshold for the body
region it might hit? Cotter checks it directly. Declare an
`iso_ts_15066` section:

```yaml
iso_ts_15066:
  m_robot: 5.0                 # effective robot mass at the TCP (kg), incl. payload
  speed_key: cotter/tcp_speed  # per-step info key holding TCP linear velocity
  contact_type: transient      # transient (dynamic) or quasi_static (clamping)
  regions: [chest, hand_finger, skull_forehead]   # omit for the full library
```

For each region, Cotter back-solves the maximum permissible contact speed
from the ISO/TS 15066 collision model — `F = v·√(k·μ)`, reduced mass
`1/μ = 1/m_robot + 1/m_human` — and flags any timestep whose TCP speed
would produce a force over that region's limit, reporting the binding
(most restrictive) region and the implied contact force.

> The bundled per-region limits (`cotter.ISO_TS_15066_LIMITS`) are the
> widely-published approximations and are **user-editable** — confirm them
> against the purchased ISO/TS 15066 before relying on them for
> certification.

#### Clause traceability

Conformity assessment is clause-by-clause. Declare which checks evidence
each regulatory clause and Cotter reports every clause as verified,
failed, or **unverified** — the coverage-gap view an auditor asks for:

```yaml
traceability:
  EHSR-1.3.7:
    description: "moving parts of machinery"
    checks: [hard_limits, iso_ts_15066_pfl]
  AI-Act-15:
    description: "robustness & accuracy"
    checks: [learned_ppo, speed_cap]
```

A clause is *failed* if any of its checks failed, *verified* if it has a
passing check and none failed, else *unverified* (no evidence). The result
is a `traceability`-category entry that fails the report if any clause is
failed or unverified.

#### Reports (JSON + HTML + JUnit + Markdown)

Every run prints a console summary and can write four artifacts:

- **JSON** (`report:` in the config, or `--report`) — the machine-readable
  evidence, one object per category with the full statistics.
- **HTML** (`report_html:` in the config, or `--report-html`) — a single
  self-contained page you can open in a browser, drop into a pull request,
  or attach to a demo. No external assets, no JavaScript, adapts to the
  viewer's light/dark theme.
- **JUnit XML** (`report_junit:` in the config, or `--report-junit`) — each
  category as a `<testcase>`, so a Cotter run shows up as native test
  results in GitHub Actions, GitLab, Jenkins, CircleCI, etc.
- **Markdown** (`report_md:` in the config, or `--report-md`) — a shareable
  plain-text report to paste into a PR, an issue, or a wiki.

```sh
cotter run \
    --policy artifacts/victim_ppo_inverted_pendulum.zip \
    --config examples/inverted_pendulum.yaml \
    --report report.json --report-html report.html
```


#### Reproducibility manifest

Every report (schema v2+) carries a `manifest` recording the full
provenance of the run — so a result can be reproduced and audited, not
just read:

```json
"manifest": {
  "cotter_version": "0.2.0",
  "python_version": "3.11.9",
  "platform": "Linux-6.5.0-x86_64",
  "dependencies": { "gymnasium": "1.0.0", "mujoco": "3.2.3", "torch": "2.4.1", ... },
  "env_id": "InvertedPendulum-v5",
  "base_seed": 0,
  "policy_path": "artifacts/victim.zip",
  "policy_sha256": "sha256:1f3a…"
}
```

The report also includes `content_sha256`, a digest over the report body
(excluding the timestamp and the digest itself). It is a stable id and a
tamper-evidence check.

Verify a report's integrity with `cotter verify`:

```sh
cotter verify report.json                 # recompute + check content_sha256
cotter verify report.json --policy p.zip  # also re-hash the policy vs the manifest
```

Exit 0 means verified, 1 means a check failed (the report or policy was
modified), 2 means the report is missing or invalid.

#### Comparing two policy versions

`cotter compare` runs only the regression test between a baseline and a
candidate and exits 0 (no regression) or 1 (regression detected) — a
drop-in CI gate:

```sh
cotter compare \
    --baseline old_policy.zip --candidate new_policy.zip \
    --config examples/inverted_pendulum.yaml
```

Like `run`, it accepts `--report` (JSON) and `--report-html` to write the
comparison result to disk — handy for archiving the artifact or feeding a
PR comment.

#### Diffing reports (safety budget)

Where `compare` re-runs the regression test, `cotter diff` compares two
existing **reports** and fails if any previously-passing check now fails —
a safety-budget gate across the *whole* battery, not just regression:

```sh
cotter diff baseline_report.json candidate_report.json
```

Each check is classified regressed / improved / added / removed; exit 1
means a check that used to pass now fails (0 otherwise, 2 on a bad
report). Store a baseline report and diff every retrain against it.

#### Parallel rollouts

Safety, regression, and fixed-N adversarial evaluation parallelize across
worker processes via `AsyncVectorEnv`. Set `n_workers` in the relevant
config section (default 1 = serial); SPRT stays serial by design because
it must check its boundary after each trial. Parallel results are
bit-identical to serial on the same seeds — each episode runs in an
isolated env seeded from a disjoint per-worker slice.

```yaml
safety:
  n_episodes: 40
  n_workers: 4
  limits: { cotter/joint_velocities: 5.0 }
```

#### Managing the adversary zoo

```sh
cotter zoo list                 # cached adversaries (+ --env filter)
cotter zoo prune                # drop entries with missing artifacts
```

#### Backends

`RunConfig.backend` (default `gymnasium`) selects the simulator backend
through `BackendFactory.from_name`. `GymnasiumBackend` is the CPU MuJoCo
default; `IsaacSimBackend` targets NVIDIA Isaac Sim and raises
`BackendNotAvailableError` at construction when `omni.isaac.gym` is not
installed (it is not exercised on the CPU dev machine).

### Quickstart (Python API)

```python
import gymnasium as gym
from stable_baselines3 import PPO
from cotter import (
    CotterWrapper, SafetyLimit, TestReport, load_policy, run_rollouts,
    run_sprt, evaluate_safety, mcnemar_exact, run_adversarial_test,
    rollout_one, make_seed_sequence, JOINT_VELOCITIES, ACTUATOR_FORCES,
)

# 1. Wrap any Gymnasium MuJoCo env; the wrapper exposes qvel,
#    actuator_force, contact count, and per-body contact-force
#    magnitudes in every step's info dict.
env = CotterWrapper(gym.make("InvertedPendulum-v5"))

# 2. Load the policy under test (SB3 .zip, raw torch .pt, or .onnx).
#    Observation/action spaces are validated and mismatches fail loudly.
policy = load_policy("artifacts/victim_ppo_inverted_pendulum.zip", env, algo=PPO)

# 3. Define task success and run the categories you need.
def success(total_reward, length, terminated, truncated, final_info):
    return length >= 1000  # survived the full horizon

seeds = make_seed_sequence(50, base_seed=0)
perf = run_sprt(
    lambda i: rollout_one(policy, env, seeds[i], success).success,
    p0=0.80, p1=0.95, alpha=0.05, beta=0.05, n_max=50,
)

rollouts = run_rollouts(policy, env, 20, success, base_seed=1)
safe = evaluate_safety(rollouts.episode_infos, [
    SafetyLimit(JOINT_VELOCITIES, 5.0),
    SafetyLimit(ACTUATOR_FORCES, 2.5),
])

adv = run_adversarial_test(policy, env, success, epsilon=0.07, n_episodes=20)

# 4. Aggregate into a report (console summary + JSON + HTML artifacts).
report = TestReport(policy_name="my_policy", env_id="InvertedPendulum-v5")
report.add_sprt(perf)
report.add_safety(safe)
report.add_adversarial(adv)
print(report.summary())
report.to_json("report.json")
report.to_html("report.html")   # self-contained, shareable page
```

### Demo

```sh
python examples/demo.py
```

Runs all four categories against a checked-in PPO policy and writes
`artifacts/demo_report.json`. Takes ~40 s on Apple Silicon CPU (dominated
by training the adversary; pass `--skip-adversary-training` to use only
the random baseline). The victim can be retrained from scratch with
`python scripts/train_victim.py` (~17 s, 100k timesteps,
eval reward 1000.0 ± 0.0).

#### Demo environment choice

The demo uses **InvertedPendulum-v5**, chosen deliberately for
reliability over spectacle: it steps fast on CPU, PPO solves it in
seconds (so the whole pipeline is verifiable end-to-end in one sitting),
and its MuJoCo `data` exposes physically meaningful joint velocities,
actuator forces, and contact counts for the safety checks. Nothing in
Cotter is specific to this env — `CotterWrapper` works with any
Gymnasium MuJoCo environment with Box spaces.

#### Real captured results

Verbatim summary from an executed run (2026-07-07, seed 0, M5 CPU):

```
==============================================================================
COTTER TEST REPORT — policy 'victim_ppo' on InvertedPendulum-v5
generated 2026-07-07T12:54:58+00:00
==============================================================================
[PASS] performance/sprt_success_rate
       PASS: 18/18 successes (100.0%) after 18 sequential trials (H0 p<=0.8, H1 p>=0.95)
[PASS] safety/hard_limits
       PASS: no violations in 20020 timesteps across 20 trials
[FAIL] regression/success_mcnemar
       REGRESSION: baseline 1.000 vs candidate 0.000 over 30 paired trials (p=9.31e-10, mcnemar_exact_one_sided)
[FAIL] regression/return_wilcoxon
       REGRESSION: baseline 1000.000 vs candidate 94.900 over 30 paired trials (p=8.63e-07, wilcoxon_signed_rank_one_sided)
[PASS] adversarial/random_baseline
       PASS: success rate 100.0% clean -> 100.0% under random linf perturbation (eps=0.07, n=20, required >= 50%) [uniform random baseline]
[FAIL] adversarial/learned_ppo
       FAIL: success rate 100.0% clean -> 0.0% under ppo linf perturbation (eps=0.07, n=20, required >= 50%) [trained PPO adversary]
------------------------------------------------------------------------------
OVERALL: FAIL (3 failing, 3 passing, 0 informational)
==============================================================================
```

The FAILs are the point of the demo: the regression category is fed a
deliberately undertrained candidate and catches it (p ≈ 10⁻⁹ from just
30 paired episodes), and the adversarial category shows the headline
result — **at a perturbation budget where random sensor noise is
completely harmless (100% success), a learned adversary drives the same
policy to 0%.** Random-noise robustness testing alone would have
passed this policy.

### Locomotion demo (Ant-v5)

A PPO victim trained on the MuJoCo quadruped (500k steps,
`scripts/train_ant_victim.py`), tested with all four categories via
`cotter run --policy artifacts/victim_ant.zip --config examples/ant.yaml`.
Real captured report (2026-07-08, seed 0, M5 CPU):

```
COTTER TEST REPORT — policy 'victim_ant' on Ant-v5
[PASS] performance/sprt_success_rate
       PASS: 7/7 successes (100.0%, 95% CI [59.0%, 100.0%]) after 7 sequential trials (H0 p<=0.5, H1 p>=0.8)
[PASS] safety/hard_limits
       PASS: no violations in 12813 timesteps across 20 trials
[PASS] regression/success_mcnemar
       NO_REGRESSION: baseline 0.000 vs candidate 0.950 over 20 paired trials (p=1, discordant_odds_ratio=0, ...)
[PASS] regression/x_position_wilcoxon
       NO_REGRESSION: baseline -0.066 vs candidate 9.446 over 20 paired trials (p=1, rank_biserial_correlation=0.971, ...)
[PASS] adversarial/random_baseline
       PASS: success rate 100.0% clean -> 75.0% [50.9%, 91.3%] under random linf perturbation (eps=1.0, n=20, required >= 50%)
[PASS] adversarial/learned_ppo
       PASS: success rate 100.0% clean -> 95.0% [75.1%, 99.9%] under ppo linf perturbation (eps=1.0, n=20, required >= 50%)
OVERALL: PASS (0 failing, 6 passing, 0 informational)
```

Locomotion needs the right success signal: Ant's per-step *survival
bonus* means a policy that stands still scores high total reward, so raw
return would rank a do-nothing policy above a walking one. The demo
therefore defines success as **forward displacement** (`min_info` on
`x_position`) and runs the regression on the same metric. That cleanly
separates the trained victim (95% success, ~9.4 m forward) from the
random-init baseline (0%, ~0 m). Here the learned adversary happened to
underperform the random baseline at this budget (the PPO attacker is
time-boxed); Cotter reports both honestly.

### Real manipulation demo (HER + SAC)

Cotter handles the `Dict` observation spaces used by
[gymnasium-robotics](https://robotics.farama.org/) Fetch/manipulation
envs, where success is a goal flag (`{type: info_flag, key: is_success}`)
rather than a reward threshold.

The intended target was **FetchPickAndPlace-v4** trained with HER+SAC
(`scripts/train_fetch_pickplace.py`), but it did not converge on the M5
CPU within the time budget (0% success through 100k steps). Per the
documented fallback the demo uses the much easier **FetchReachDense-v4**,
which the same HER+SAC recipe solves to 100% in about a minute. Real
captured report from `cotter run --policy
artifacts/victim_fetch_reach_hersac.zip --config
examples/fetch_pickplace.yaml`:

```
COTTER TEST REPORT — policy 'victim_fetch_reach_hersac' on FetchReachDense-v4
[PASS] performance/sprt_success_rate
       PASS: 8/8 successes (100.0%, 95% CI [63.1%, 100.0%]) after 8 sequential trials (H0 p<=0.4, H1 p>=0.6)
[PASS] safety/hard_limits
       PASS: no violations in 1020 timesteps across 20 trials
[PASS] regression/success_mcnemar
       NO_REGRESSION: baseline 0.033 vs candidate 1.000 over 30 paired trials (p=1, discordant_odds_ratio=0, ...)
[PASS] regression/return_wilcoxon
       NO_REGRESSION: baseline -8.198 vs candidate -1.013 over 30 paired trials (p=1, rank_biserial_correlation=1, ...)
[PASS] adversarial/random_baseline
       PASS: success rate 100.0% clean -> 55.0% [31.5%, 76.9%] under random linf perturbation (eps=0.1, n=20)
[FAIL] adversarial/learned_ppo
       FAIL: success rate 100.0% clean -> 0.0% [0.0%, 16.8%] under ppo linf perturbation (eps=0.1, n=20, required >= 50%)
OVERALL: FAIL (1 failing, 5 passing, 0 informational)
```

The safety limits target Fetch's joint velocities and contacts (its
end-effector is mocap-controlled, so `actuator_forces` is empty and a
limit on it passes trivially). **Adversarial perturbation works on Dict
observations**: it perturbs only the sensed-state `observation` sub-key
(leaving the goal keys untouched), and the headline result reappears on
a manipulation env — the learned PPO adversary drives the victim to 0%
at ε = 0.1 where random noise of the same budget only reaches 55%.

Regression *detection* is a one-liner. Comparing the trained victim
against its random-init counterpart flags the difference immediately:

```
$ cotter compare --baseline victim_fetch_reach_hersac.zip \
      --candidate victim_fetch_reach_randominit.zip --config examples/fetch_pickplace.yaml
[FAIL] regression/success_mcnemar
       REGRESSION: baseline 1.000 vs candidate 0.033 over 30 paired trials (p=1.86e-09, discordant_odds_ratio=inf, ...)
[FAIL] regression/return_wilcoxon
       REGRESSION: baseline -1.013 vs candidate -8.198 over 30 paired trials (p=9.31e-10, rank_biserial_correlation=-1, ...)
OVERALL: FAIL (2 failing, 0 passing, 0 informational)   # exit code 1
```

### Adversary zoo

Trained adversaries are expensive and specific to what they attack, so
`cotter.zoo.AdversaryZoo` caches them keyed by
`(env_id, victim_hash, epsilon)`. Set `use_zoo: true` in a config's
adversarial section and the first run trains and stores the attacker;
later runs on the same victim reuse it instead of retraining. The victim
hash is taken over the policy artifact (or its parameter tensors), so a
retrained victim never silently reuses a stale adversary.

#### Pretrained adversaries (transfer attacks)

`cotter.zoo.PretrainedZoo` is a different registry: keyed by **robot
class** — `(robot_class, env_id, epsilon, attack)` — not by victim. An
adversary trained per class transfers to *any* compatible victim on that
env (adversarial policies exploit the environment, not victim-specific
weights), so you can attack your own policy without training one:

```yaml
adversarial:
  epsilon: 0.05
  pretrained: franka-panda    # transfer-attack from the pretrained zoo
```

The run loads the class adversary, checks it matches the env, and reports
a `pretrained_<class>_<surface>` category (a missing class or incompatible
adversary is skipped, never fatal). Inspect the registry with
`cotter pretrained list`.

### Architecture

```
cotter/
├── cli.py               # `cotter run` / `compare` / `zoo` entrypoints
├── config.py            # YAML config schema + loader
├── pipeline.py          # executes the declared categories, aggregates a report
├── backends.py          # simulator backend abstraction (gymnasium / isaac-sim)
├── success.py           # declarative success criteria (min_length/return/info_flag)
├── stats.py             # Clopper-Pearson exact binomial confidence intervals
├── policy.py            # black-box loading (SB3 .zip / torch .pt) + space validation
├── runner.py            # seeded rollouts (serial + parallel) -> EpisodeRecords
├── envs/
│   ├── wrapper.py       # instruments info dict with qvel / actuator_force / contacts
│   ├── registry.py      # resolves gymnasium-robotics (and other) extension envs
│   └── factory.py       # picklable env factory for parallel rollouts
├── report.py            # TestReport: console summary + JSON (results container only)
├── render.py            # self-contained HTML rendering of a TestReport
├── zoo/                 # adversary registries: victim-keyed cache + class-keyed pretrained
└── tests/
    ├── sprt.py          # Wald's sequential probability ratio test (+ CI)
    ├── safety.py        # per-timestep hard limits, zero tolerance
    ├── regression.py    # exact McNemar + Wilcoxon on matched pairs (+ effect sizes)
    └── adversarial.py   # observation-perturbation attack (PPO or random, + CI)
```

Design notes:

- **Space validation fails loudly.** Loading a policy checks its declared
  and functional observation/action shapes against the env — the #1
  real-world integration bug surfaces at load time, not mid-rollout.
- **Shared seeds everywhere it matters.** Regression pairs and
  clean-vs-attacked comparisons run on identical seed sequences, so
  differences are attributable to the policy, not the physics draw.
- **The adversarial floor never fails.** If PPO adversary training
  errors, `get_adversary` falls back to the random baseline and says so
  in the result — the category always produces a number.
- **Config-driven, seed-reproducible runs.** `cotter run --config
  run.yaml` executes whichever categories the YAML declares; every
  category derives its seeds from one `base_seed`, so enabling or
  disabling a category never perturbs another's rollouts.

</details>

## Related work

Cotter stands on other people's work. If you want the theory, start here:

- STEP, sequential tests for comparing robot policies
  ([arXiv:2503.10966](https://arxiv.org/abs/2503.10966)), with a reference
  implementation at
  [TRI-ML/sequentialized_barnard_tests](https://github.com/TRI-ML/sequentialized_barnard_tests).
- Robot learning as an empirical science
  ([arXiv:2409.09491](https://arxiv.org/abs/2409.09491)), on evaluation
  practice.
- LIBERO-Plus ([arXiv:2510.13626](https://arxiv.org/abs/2510.13626)) and
  LIBERO-PRO ([arXiv:2510.03827](https://arxiv.org/abs/2510.03827)), on how
  benchmark scores fall under small perturbations.
- [LeRobot](https://github.com/huggingface/lerobot), whose eval loop
  `cotter lerobot` runs underneath.

## Contributing

Issues and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).
If Cotter prints a number you think is wrong, please open an issue. That
is the most useful bug report this project can get.

## License

MIT.
