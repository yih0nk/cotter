"""Evaluate Hugging Face LeRobot policies, optionally under perturbation, through LeRobot's own eval loop."""

from __future__ import annotations

import contextlib
import json
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

PERTURBATIONS = {
    "state_noise": "Gaussian noise (std, in the state's own units) added to proprioceptive observations",
    "image_noise": "Gaussian noise (std, 0-255 scale) added to every camera pixel",
    "brightness": "camera brightness multiplier (1.0 = unchanged)",
    "image_shift": "shift every camera image right and down by this many pixels",
    "frame_drop": "probability that the policy sees the previous observation again",
    "action_noise": "Gaussian noise (std, in action units) added to every action",
    "action_delay": "number of control steps each action is delayed by",
}


class LeRobotNotInstalledError(ImportError):
    """LeRobot is not importable in this environment."""


@dataclass
class Perturbation:
    state_noise: float = 0.0
    image_noise: float = 0.0
    brightness: float = 1.0
    image_shift: int = 0
    frame_drop: float = 0.0
    action_noise: float = 0.0
    action_delay: int = 0

    def __post_init__(self) -> None:
        for name in ("state_noise", "image_noise", "action_noise"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0; got {getattr(self, name)}")
        if self.brightness < 0:
            raise ValueError(f"brightness must be >= 0; got {self.brightness}")
        if not 0.0 <= self.frame_drop < 1.0:
            raise ValueError(f"frame_drop must be in [0, 1); got {self.frame_drop}")
        if self.image_shift < 0 or int(self.image_shift) != self.image_shift:
            raise ValueError(f"image_shift must be a whole number >= 0; got {self.image_shift}")
        if self.action_delay < 0 or int(self.action_delay) != self.action_delay:
            raise ValueError(f"action_delay must be a whole number >= 0; got {self.action_delay}")
        self.image_shift, self.action_delay = int(self.image_shift), int(self.action_delay)

    @property
    def is_identity(self) -> bool:
        return self == Perturbation()

    @classmethod
    def parse(cls, specs: Sequence[str]) -> "Perturbation":
        """Build from CLI-style 'name=value' strings."""
        values: dict[str, Any] = {}
        for spec in specs:
            name, sep, raw = spec.partition("=")
            if not sep or name not in PERTURBATIONS:
                raise ValueError(
                    f"bad perturbation '{spec}'; expected name=value with name in {sorted(PERTURBATIONS)}"
                )
            try:
                values[name] = float(raw)
            except ValueError:
                raise ValueError(f"perturbation '{spec}': '{raw}' is not a number") from None
        return cls(**values)

    def describe(self) -> str:
        changed = {k: v for k, v in asdict(self).items() if v != getattr(Perturbation(), k)}
        return ", ".join(f"{k}={v:g}" for k, v in changed.items()) or "none"


def _is_image(value: np.ndarray) -> bool:
    return value.dtype == np.uint8 and value.ndim >= 3


def perturb_observation(obs: Any, p: Perturbation, rng: np.random.Generator) -> Any:
    """Apply the sensor perturbations to a (possibly nested) observation."""
    if isinstance(obs, dict):
        return {key: perturb_observation(value, p, rng) for key, value in obs.items()}
    if not isinstance(obs, np.ndarray):
        return obs
    if _is_image(obs):
        if p.image_noise == 0 and p.brightness == 1.0 and p.image_shift == 0:
            return obs
        img = obs.astype(np.float32)
        if p.brightness != 1.0:
            img *= np.float32(p.brightness)
        if p.image_noise:
            noise = rng.standard_normal(img.shape, dtype=np.float32)
            noise *= np.float32(p.image_noise)
            img += noise
        np.rint(img, out=img)
        np.clip(img, 0, 255, out=img)
        img = img.astype(np.uint8)
        if p.image_shift:
            # images are (..., H, W, C); shifted-in pixels are black
            shifted = np.zeros_like(img)
            s = p.image_shift
            shifted[..., s:, s:, :] = img[..., : img.shape[-3] - s, : img.shape[-2] - s, :]
            img = shifted
        return img
    if np.issubdtype(obs.dtype, np.floating) and p.state_noise:
        return (obs + rng.normal(0.0, p.state_noise, size=obs.shape)).astype(obs.dtype)
    return obs


class PerturbedVectorEnv:
    """Wrap a vector env so the policy sees perturbed observations and its actions are perturbed."""

    def __init__(self, env: Any, perturbation: Perturbation, seed: int = 0) -> None:
        self._env = env
        self._p = perturbation
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self._last_obs: Any = None
        self._pending: list[np.ndarray] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)

    def reset(self, *, seed=None, options=None):
        # reseed from the episode seeds so a perturbed run is reproducible
        first = seed[0] if isinstance(seed, (list, tuple)) and seed else seed
        self._rng = np.random.default_rng([self._seed, int(first) if first is not None else 0])
        self._pending = []
        obs, info = self._env.reset(seed=seed, options=options)
        self._last_obs = perturb_observation(obs, self._p, self._rng)
        return self._last_obs, info

    def step(self, action):
        action = np.asarray(action)
        if self._p.action_noise:
            action = action + self._rng.normal(0.0, self._p.action_noise, size=action.shape).astype(action.dtype)
        if self._p.action_delay:
            self._pending.append(action)
            # hold the first action until the delay line fills
            action = self._pending.pop(0) if len(self._pending) > self._p.action_delay else self._pending[0]
        obs, reward, terminated, truncated, info = self._env.step(action)
        seen = perturb_observation(obs, self._p, self._rng)
        if self._p.frame_drop and self._rng.random() < self._p.frame_drop:
            seen = self._last_obs
        self._last_obs = seen
        return seen, reward, terminated, truncated, info


@dataclass
class LeRobotEval:
    policy: str
    env_type: str
    task: str | None
    seed: int
    perturbation: dict
    overrides: list[str]
    tasks: dict[str, list[bool]]
    rewards: dict[str, list[float]] = field(default_factory=dict)
    seconds: float | None = None
    lerobot_version: str | None = None

    @property
    def successes(self) -> list[bool]:
        return [o for outcomes in self.tasks.values() for o in outcomes]

    def to_dict(self) -> dict:
        return asdict(self)


def _import_lerobot_eval():
    try:
        import lerobot.scripts.lerobot_eval as module
    except ImportError as exc:
        raise LeRobotNotInstalledError(
            'this command needs LeRobot (Python 3.12+); install it with: pip install "cotterbot[lerobot]"'
        ) from exc
    return module


@contextlib.contextmanager
def _patched(obj: Any, name: str, value: Any):
    original = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, original)


def evaluate(
    policy: str,
    env_type: str,
    task: str | None = None,
    n_episodes: int = 50,
    seed: int = 1000,
    batch_size: int = 10,
    device: str = "cpu",
    perturbation: Perturbation | None = None,
    overrides: Sequence[str] = (),
    output_dir: str | Path | None = None,
    videos: int = 0,
) -> LeRobotEval:
    """Run LeRobot's eval on a Hub id or local checkpoint and return per-episode outcomes.

    `videos` is how many episodes to save as mp4 under `output_dir/videos`. LeRobot's own
    default of 10 holds every frame of those episodes in memory, so the default here is 0.
    """
    if n_episodes < 1:
        raise ValueError(f"n_episodes must be >= 1; got {n_episodes}")
    if videos < 0:
        raise ValueError(f"videos must be >= 0; got {videos}")
    le = _import_lerobot_eval()
    import lerobot

    perturbation = perturbation or Perturbation()
    batch_size = min(batch_size, n_episodes)
    out = Path(output_dir) if output_dir else Path(tempfile.mkdtemp(prefix="cotter-lerobot-"))
    out.mkdir(parents=True, exist_ok=True)
    argv = [
        "lerobot-eval",
        f"--policy.path={policy}",
        f"--policy.device={device}",
        f"--env.type={env_type}",
        f"--eval.n_episodes={n_episodes}",
        f"--eval.batch_size={batch_size}",
        # in-process envs: macOS cannot run MuJoCo rendering in LeRobot's worker processes
        "--eval.use_async_envs=false",
        f"--seed={seed}",
        f"--output_dir={out}",
    ]
    if task:
        argv.append(f"--env.task={task}")
    argv.extend(f"--{o.lstrip('-')}" for o in overrides)

    make_env = le.make_env

    def make_perturbed_env(*args, **kwargs):
        envs = make_env(*args, **kwargs)
        if perturbation.is_identity:
            return envs
        return {
            group: {tid: PerturbedVectorEnv(env, perturbation, seed) for tid, env in tasks.items()}
            for group, tasks in envs.items()
        }

    eval_policy_all = le.eval_policy_all

    def eval_with_video_budget(*args, **kwargs):
        kwargs["max_episodes_rendered"] = videos
        if videos == 0:
            kwargs["videos_dir"] = None
        return eval_policy_all(*args, **kwargs)

    with (
        _patched(sys, "argv", argv),
        _patched(le, "make_env", make_perturbed_env),
        _patched(le, "eval_policy_all", eval_with_video_budget),
    ):
        le.eval_main()

    info = json.loads((out / "eval_info.json").read_text())
    tasks, rewards = {}, {}
    for entry in info["per_task"]:
        name = f"{entry['task_group']}/{entry['task_id']}"
        tasks[name] = [bool(s) for s in entry["metrics"]["successes"]]
        rewards[name] = [float(r) for r in entry["metrics"].get("sum_rewards", [])]
    return LeRobotEval(
        policy=policy,
        env_type=env_type,
        task=task,
        seed=seed,
        perturbation=asdict(perturbation),
        overrides=list(overrides),
        tasks=tasks,
        rewards=rewards,
        seconds=info.get("overall", {}).get("eval_s"),
        lerobot_version=getattr(lerobot, "__version__", None),
    )


@dataclass
class ABResult:
    a: LeRobotEval
    b: LeRobotEval | None
    episodes: int
    stopped_early: bool
    label_a: str
    label_b: str | None

    def to_dict(self) -> dict:
        return {
            "a": self.a.to_dict(),
            "b": self.b.to_dict() if self.b else None,
            "episodes": self.episodes,
            "stopped_early": self.stopped_early,
            "label_a": self.label_a,
            "label_b": self.label_b,
        }


def _extend(total: LeRobotEval | None, part: LeRobotEval) -> LeRobotEval:
    if total is None:
        return part
    for name, outcomes in part.tasks.items():
        total.tasks.setdefault(name, []).extend(outcomes)
        total.rewards.setdefault(name, []).extend(part.rewards.get(name, []))
    total.seconds = (total.seconds or 0.0) + (part.seconds or 0.0)
    return total


def run_ab(
    policy: str,
    env_type: str,
    task: str | None = None,
    max_episodes: int = 100,
    chunk: int = 20,
    seed: int = 1000,
    batch_size: int = 10,
    device: str = "cpu",
    perturbation: Perturbation | None = None,
    overrides: Sequence[str] = (),
    compare_policy: str | None = None,
    stop_when_decided: bool = True,
    alpha: float = 0.05,
    log=print,
) -> ABResult:
    """Evaluate A, and B on the same seeds if a variant is given, stopping once the answer is clear."""
    from cotter import evalstats as es

    if max_episodes < 1 or chunk < 1:
        raise ValueError("max_episodes and chunk must be >= 1")
    perturbation = perturbation or Perturbation()
    has_b = bool(compare_policy or overrides or not perturbation.is_identity)
    label_a = policy
    parts = [compare_policy] if compare_policy else []
    parts += [f"perturbed ({perturbation.describe()})"] if not perturbation.is_identity else []
    parts += [" ".join(overrides)] if overrides else []
    label_b = ", ".join(parts) if has_b else None

    a: LeRobotEval | None = None
    b: LeRobotEval | None = None
    done, stopped = 0, False
    while done < max_episodes:
        n = min(chunk, max_episodes - done)
        common: dict[str, Any] = dict(
            env_type=env_type, task=task, n_episodes=n, seed=seed + done, batch_size=batch_size, device=device
        )
        a = _extend(a, evaluate(policy, **common))
        if has_b:
            b = _extend(b, evaluate(compare_policy or policy, perturbation=perturbation, overrides=overrides, **common))
        done += n
        if b is not None:
            c = es.compare_paired(a.successes, b.successes, 1 - alpha)
            log(
                f"[cotter] {done} episodes: A {sum(a.successes)}/{done}, B {sum(b.successes)}/{done}, "
                f"e-value {c.e_value_peak:.3g} (decided at {1 / alpha:g})"
            )
            if stop_when_decided and c.anytime_significant and done < max_episodes:
                stopped = True
                break
        else:
            lo, hi = es.confidence_sequence(sum(a.successes), done, alpha)
            log(f"[cotter] {done} episodes: {sum(a.successes)}/{done}, anytime-valid interval [{100 * lo:.1f}%, {100 * hi:.1f}%]")
    assert a is not None  # the loop runs at least once
    return ABResult(a=a, b=b, episodes=done, stopped_early=stopped, label_a=label_a, label_b=label_b)
