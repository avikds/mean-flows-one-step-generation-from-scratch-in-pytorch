"""
Mean Flows: One-step Generation from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - interpolate
def interpolate(x, eps, t):
    """
    Return (z, v):
    - z: Interpolated point along the flow path.
    - v: Conditional velocity along the path.

    The flow path is defined as:
        z_t = (1 - t) * x + t * eps

    The conditional velocity is:
        v_t = eps - x
    """

    # Compute the interpolated point at time t.
    z = (1 - t) * x + t * eps

    # Compute the constant conditional velocity.
    v = eps - x

    return z, v

