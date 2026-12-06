"""Opt-in IPOPT barrier policies for the BM staircase."""
MONOTONE = {"mu_strategy": "monotone", "mu_init": 1e-3}
BM_PRESETS = {
    "default": {},
    "monotone_small_mu": {"IpoptOptions": MONOTONE},
    "monotone_warm_lift": {"IpoptOptions": MONOTONE, "WarmStartDuals": True},
}
