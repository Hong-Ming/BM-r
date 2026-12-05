from ._staircase import staircase


def bm_full_l2(weight, bias, cost, image, radius, params=None):
    """Solve the bm_full_l2 relaxation and return the factor, bound, summary and history."""
    return staircase(weight, bias, cost, image, radius, params, "l2", True)
