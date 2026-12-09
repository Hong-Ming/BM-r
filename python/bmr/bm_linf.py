from ._staircase import staircase


def bm_linf(weight, bias, cost, image, radius, params=None):
    """Solve the bm_linf relaxation and return the factor, bound, summary and history."""
    return staircase(weight, bias, cost, image, radius, params, "linf", False)
