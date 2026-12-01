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

# Step 2 - time_embedding
import torch


def time_embedding(t, dim, scale=10.0, max_period=100.0):
    """
    Generate sinusoidal embeddings for time values.

    Args:
        t: Time tensor of shape (B, 1).
        dim: Embedding dimension (must be even).
        scale: Scaling factor applied to time.
        max_period: Controls the range of embedding frequencies.

    Returns:
        Tensor of shape (B, dim), containing cosine values
        followed by sine values.
    """

    # Half of the embedding dimensions are assigned to cosines
    # and the remaining half to sines.
    half = dim // 2

    # Generate exponentially decreasing frequencies.
    # Use the same dtype and device as the input time tensor.
    frequencies = max_period ** (
        -torch.arange(half, dtype=t.dtype, device=t.device) / half
    )

    # Compute scaled time-frequency products.
    # Broadcasting produces a tensor of shape (B, half).
    angles = scale * t * frequencies.unsqueeze(0)

    # Concatenate cosine and sine embeddings.
    embedding = torch.cat(
        [torch.cos(angles), torch.sin(angles)],
        dim=-1
    )

    return embedding

