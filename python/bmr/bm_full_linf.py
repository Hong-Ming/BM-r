from ._staircase import staircase


def bm_full_linf(weight, bias, cost, image, radius, params=None):
    """Solve the bm_full_linf relaxation and return the factor, bound, summary and history."""
    return staircase(weight, bias, cost, image, radius, params, "linf", True)
