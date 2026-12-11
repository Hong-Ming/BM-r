"""IPOPT barrier policies for the BM staircase."""
DEFAULT_PRESET = "monotone_warm_lift"
DEFAULT_FALLBACK = "adaptive_loqo"
MONOTONE = {"mu_strategy": "monotone", "mu_init": 1e-3}
BM_PRESETS = {
    "default": {"IpoptOptions": {"mu_strategy": "adaptive"}},
    "monotone_small_mu": {"IpoptOptions": MONOTONE},
    "monotone_warm_lift": {"IpoptOptions": MONOTONE, "WarmStartDuals": True},
    "monotone_gentle_lift": {
        "IpoptOptions": dict(MONOTONE, perturb_inc_fact=1.5, perturb_inc_fact_first=2.0),
        "LiftIpoptOptions": {"mu_init": 1e-5},
        "WarmStartDuals": True,
    },
    "adaptive_loqo": {"IpoptOptions": {"mu_strategy": "adaptive", "mu_oracle": "loqo"}},
    "monotone_warm_lift_negcurv": {"IpoptOptions": dict(MONOTONE, neg_curv_test_tol=1e-10),
                                   "WarmStartDuals": True},
    "default_negcurv": {"IpoptOptions": {"mu_strategy": "adaptive", "neg_curv_test_tol": 1e-10}},
    "adaptive_probing_affine": {"IpoptOptions": {"mu_strategy": "adaptive", "mu_oracle": "probing",
                                                 "corrector_type": "affine"}},
}


def solver_options(preset, overrides, warm_start_duals):
    """Resolve one named policy, allowing individual IPOPT and warm-start overrides."""
    if not isinstance(preset, str) or preset not in BM_PRESETS:
        raise ValueError(f"Unknown BM preset {preset!r}")
    policy = BM_PRESETS[preset]
    if warm_start_duals is None:
        warm_start_duals = policy.get("WarmStartDuals", False)
    return policy["IpoptOptions"] | overrides, warm_start_duals
