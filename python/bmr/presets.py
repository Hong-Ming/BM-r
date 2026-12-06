"""Opt-in IPOPT barrier policies for the BM staircase."""
MONOTONE = {"mu_strategy": "monotone", "mu_init": 1e-3}
BM_PRESETS = {
    "default": {},
    "monotone_small_mu": {"IpoptOptions": MONOTONE},
    "monotone_warm_lift": {"IpoptOptions": MONOTONE, "WarmStartDuals": True},
    # Stall-option test (plan 26_12_06): generic IPOPT options only.
    "adaptive_loqo": {"IpoptOptions": {"mu_strategy": "adaptive", "mu_oracle": "loqo"}},
    "monotone_warm_lift_negcurv": {"IpoptOptions": dict(MONOTONE, neg_curv_test_tol=1e-10),
                                   "WarmStartDuals": True},
    "default_negcurv": {"IpoptOptions": {"neg_curv_test_tol": 1e-10}},
    "adaptive_probing_affine": {"IpoptOptions": {"mu_strategy": "adaptive", "mu_oracle": "probing",
                                                 "corrector_type": "affine"}},
}
