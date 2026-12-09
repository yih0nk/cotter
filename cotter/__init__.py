"""Cotter — compliance testing for AI-controlled robot policies.

Load a trained policy as a black box, run it through standardized test
categories (performance, safety, regression, adversarial) in a MuJoCo
simulation, and get structured pass/fail results with statistical
guarantees.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cotter.envs.wrapper import (
        ACTUATOR_FORCES,
        CONTACT_COUNT,
        CONTACT_FORCES,
        INSTRUMENTED_KEYS,
        JOINT_VELOCITIES,
        CotterWrapper,
    )
    from cotter.policy import (
        Policy,
        SB3Policy,
        SpaceMismatchError,
        TorchPolicy,
        load_policy,
        validate_spaces,
    )
    from cotter.evalstats import (
        ClaimCheck,
        Comparison,
        OutcomeFormatError,
        RateSummary,
        check_claim,
        compare_paired,
        compare_unpaired,
        confidence_sequence,
        detectable_difference,
        episodes_needed,
        load_outcomes,
        paired_e_process,
        power_two_rates,
        summarize_rate,
        wilson_interval,
    )
    from cotter.report import TestReport
    from cotter.runner import (
        EpisodeRecord,
        RolloutSet,
        make_seed_sequence,
        rollout_one,
        run_rollouts,
        run_rollouts_parallel,
    )
    from cotter.tests.adversarial import (
        AdversarialResult,
        NullAdversary,
        ObservationPerturbationEnv,
        RandomAdversary,
        get_adversary,
        run_adversarial_test,
        train_adversary,
    )
    from cotter.tests.action_adversarial import (
        ActionPerturbationEnv,
        ActionPerturbedPolicy,
        NullActionAdversary,
        PPOActionAdversary,
        RandomActionAdversary,
        get_action_adversary,
        run_action_adversarial_test,
        train_action_adversary,
    )
    from cotter.tests.transfer import (
        IncompatibleAdversaryError,
        check_adversary_compatible,
        transfer_attack,
    )
    from cotter.tests.iso15066 import (
        ISO_TS_15066_LIMITS,
        BodyRegion,
        PFLResult,
        body_region,
        collision_energy,
        evaluate_pfl,
        max_relative_speed,
        peak_force,
        reduced_mass,
        region_limits,
    )
    from cotter.tests.stl import (
        STLResult,
        episode_robustness,
        evaluate_stl,
        extract_dataset,
    )
    from cotter.falsify import FalsificationResult, falsify, stl_scenario_objective
    from cotter.coverage import CoverageResult, sobol_scenarios, sweep
    from cotter.diff import DiffResult, diff_reports
    from cotter.traceability import TraceabilityResult, build_traceability
    from cotter.zoo import AdversaryZoo, ZooEntry, victim_hash
    from cotter.zoo.pretrained import PretrainedEntry, PretrainedZoo
    from cotter.tests.regression import (
        RegressionDecision,
        RegressionResult,
        mcnemar_exact,
        wilcoxon_regression,
    )
    from cotter.tests.safety import (
        SafetyDecision,
        SafetyLimit,
        SafetyResult,
        SafetyViolation,
        check_step,
        evaluate_safety,
    )
    from cotter.backends import (
        BackendFactory,
        BackendNotAvailableError,
        GymnasiumBackend,
        IsaacSimBackend,
    )
    from cotter.stats import clopper_pearson
    from cotter.tests.sprt import SPRT, SPRTDecision, SPRTResult, run_sprt

# name -> defining module; resolved on first access so `import cotter` stays light
_LAZY = {
    "ACTUATOR_FORCES": "cotter.envs.wrapper",
    "CONTACT_COUNT": "cotter.envs.wrapper",
    "CONTACT_FORCES": "cotter.envs.wrapper",
    "INSTRUMENTED_KEYS": "cotter.envs.wrapper",
    "JOINT_VELOCITIES": "cotter.envs.wrapper",
    "CotterWrapper": "cotter.envs.wrapper",
    "Policy": "cotter.policy",
    "SB3Policy": "cotter.policy",
    "SpaceMismatchError": "cotter.policy",
    "TorchPolicy": "cotter.policy",
    "load_policy": "cotter.policy",
    "validate_spaces": "cotter.policy",
    "ClaimCheck": "cotter.evalstats",
    "Comparison": "cotter.evalstats",
    "OutcomeFormatError": "cotter.evalstats",
    "RateSummary": "cotter.evalstats",
    "check_claim": "cotter.evalstats",
    "compare_paired": "cotter.evalstats",
    "compare_unpaired": "cotter.evalstats",
    "confidence_sequence": "cotter.evalstats",
    "detectable_difference": "cotter.evalstats",
    "episodes_needed": "cotter.evalstats",
    "load_outcomes": "cotter.evalstats",
    "paired_e_process": "cotter.evalstats",
    "power_two_rates": "cotter.evalstats",
    "summarize_rate": "cotter.evalstats",
    "wilson_interval": "cotter.evalstats",
    "TestReport": "cotter.report",
    "EpisodeRecord": "cotter.runner",
    "RolloutSet": "cotter.runner",
    "make_seed_sequence": "cotter.runner",
    "rollout_one": "cotter.runner",
    "run_rollouts": "cotter.runner",
    "run_rollouts_parallel": "cotter.runner",
    "AdversarialResult": "cotter.tests.adversarial",
    "NullAdversary": "cotter.tests.adversarial",
    "ObservationPerturbationEnv": "cotter.tests.adversarial",
    "RandomAdversary": "cotter.tests.adversarial",
    "get_adversary": "cotter.tests.adversarial",
    "run_adversarial_test": "cotter.tests.adversarial",
    "train_adversary": "cotter.tests.adversarial",
    "ActionPerturbationEnv": "cotter.tests.action_adversarial",
    "ActionPerturbedPolicy": "cotter.tests.action_adversarial",
    "NullActionAdversary": "cotter.tests.action_adversarial",
    "PPOActionAdversary": "cotter.tests.action_adversarial",
    "RandomActionAdversary": "cotter.tests.action_adversarial",
    "get_action_adversary": "cotter.tests.action_adversarial",
    "run_action_adversarial_test": "cotter.tests.action_adversarial",
    "train_action_adversary": "cotter.tests.action_adversarial",
    "IncompatibleAdversaryError": "cotter.tests.transfer",
    "check_adversary_compatible": "cotter.tests.transfer",
    "transfer_attack": "cotter.tests.transfer",
    "ISO_TS_15066_LIMITS": "cotter.tests.iso15066",
    "BodyRegion": "cotter.tests.iso15066",
    "PFLResult": "cotter.tests.iso15066",
    "body_region": "cotter.tests.iso15066",
    "collision_energy": "cotter.tests.iso15066",
    "evaluate_pfl": "cotter.tests.iso15066",
    "max_relative_speed": "cotter.tests.iso15066",
    "peak_force": "cotter.tests.iso15066",
    "reduced_mass": "cotter.tests.iso15066",
    "region_limits": "cotter.tests.iso15066",
    "STLResult": "cotter.tests.stl",
    "episode_robustness": "cotter.tests.stl",
    "evaluate_stl": "cotter.tests.stl",
    "extract_dataset": "cotter.tests.stl",
    "FalsificationResult": "cotter.falsify",
    "falsify": "cotter.falsify",
    "stl_scenario_objective": "cotter.falsify",
    "CoverageResult": "cotter.coverage",
    "sobol_scenarios": "cotter.coverage",
    "sweep": "cotter.coverage",
    "DiffResult": "cotter.diff",
    "diff_reports": "cotter.diff",
    "TraceabilityResult": "cotter.traceability",
    "build_traceability": "cotter.traceability",
    "AdversaryZoo": "cotter.zoo",
    "ZooEntry": "cotter.zoo",
    "victim_hash": "cotter.zoo",
    "PretrainedEntry": "cotter.zoo.pretrained",
    "PretrainedZoo": "cotter.zoo.pretrained",
    "RegressionDecision": "cotter.tests.regression",
    "RegressionResult": "cotter.tests.regression",
    "mcnemar_exact": "cotter.tests.regression",
    "wilcoxon_regression": "cotter.tests.regression",
    "SafetyDecision": "cotter.tests.safety",
    "SafetyLimit": "cotter.tests.safety",
    "SafetyResult": "cotter.tests.safety",
    "SafetyViolation": "cotter.tests.safety",
    "check_step": "cotter.tests.safety",
    "evaluate_safety": "cotter.tests.safety",
    "BackendFactory": "cotter.backends",
    "BackendNotAvailableError": "cotter.backends",
    "GymnasiumBackend": "cotter.backends",
    "IsaacSimBackend": "cotter.backends",
    "clopper_pearson": "cotter.stats",
    "SPRT": "cotter.tests.sprt",
    "SPRTDecision": "cotter.tests.sprt",
    "SPRTResult": "cotter.tests.sprt",
    "run_sprt": "cotter.tests.sprt",
}


def __getattr__(name: str):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module 'cotter' has no attribute '{name}'")
    import importlib

    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY))

__version__ = "0.4.0.dev0"

__all__ = [
    # envs
    "CotterWrapper",
    "JOINT_VELOCITIES",
    "ACTUATOR_FORCES",
    "CONTACT_COUNT",
    "CONTACT_FORCES",
    "INSTRUMENTED_KEYS",
    # policy
    "Policy",
    "SB3Policy",
    "TorchPolicy",
    "load_policy",
    "validate_spaces",
    "SpaceMismatchError",
    # runner
    "EpisodeRecord",
    "RolloutSet",
    "rollout_one",
    "run_rollouts",
    "run_rollouts_parallel",
    "make_seed_sequence",
    # performance
    "SPRT",
    "SPRTDecision",
    "SPRTResult",
    "run_sprt",
    # stats
    "clopper_pearson",
    # backends
    "BackendFactory",
    "BackendNotAvailableError",
    "GymnasiumBackend",
    "IsaacSimBackend",
    # safety
    "SafetyLimit",
    "SafetyViolation",
    "SafetyResult",
    "SafetyDecision",
    "check_step",
    "evaluate_safety",
    # regression
    "RegressionDecision",
    "RegressionResult",
    "mcnemar_exact",
    "wilcoxon_regression",
    # adversarial
    "AdversarialResult",
    "RandomAdversary",
    "NullAdversary",
    "ObservationPerturbationEnv",
    "run_adversarial_test",
    "train_adversary",
    "get_adversary",
    # action-space adversarial
    "ActionPerturbationEnv",
    "ActionPerturbedPolicy",
    "RandomActionAdversary",
    "NullActionAdversary",
    "PPOActionAdversary",
    "run_action_adversarial_test",
    "train_action_adversary",
    "get_action_adversary",
    # transfer attacks + zoo
    "transfer_attack",
    "check_adversary_compatible",
    "IncompatibleAdversaryError",
    "AdversaryZoo",
    "ZooEntry",
    "victim_hash",
    "PretrainedZoo",
    "PretrainedEntry",
    # ISO/TS 15066 power-and-force-limiting
    "ISO_TS_15066_LIMITS",
    "BodyRegion",
    "body_region",
    "reduced_mass",
    "collision_energy",
    "peak_force",
    "max_relative_speed",
    "region_limits",
    "evaluate_pfl",
    "PFLResult",
    # STL specification testing
    "evaluate_stl",
    "episode_robustness",
    "extract_dataset",
    "STLResult",
    # falsification search
    "falsify",
    "stl_scenario_objective",
    "FalsificationResult",
    # coverage sweeps
    "sweep",
    "sobol_scenarios",
    "CoverageResult",
    # report diff
    "diff_reports",
    "DiffResult",
    # clause traceability
    "build_traceability",
    "TraceabilityResult",
    # statistics on recorded eval outcomes
    "ClaimCheck",
    "Comparison",
    "OutcomeFormatError",
    "RateSummary",
    "check_claim",
    "compare_paired",
    "compare_unpaired",
    "confidence_sequence",
    "detectable_difference",
    "episodes_needed",
    "load_outcomes",
    "paired_e_process",
    "power_two_rates",
    "summarize_rate",
    "wilson_interval",
    # report
    "TestReport",
    "__version__",
]
