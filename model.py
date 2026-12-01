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

# Step 3 - MeanFlowNet
import torch.nn as nn
import torch.nn.functional as F


class MeanFlowNet(nn.Module):
    """
    Neural network u(z, r, t), optionally conditioned on a class label.

    Uses a residual MLP conditioned on the sinusoidal embeddings
    of t and the time interval (t - r).
    """

    def __init__(self, dim, hidden=128, n_blocks=3, embed_dim=32, n_classes=0):
        super().__init__()

        # Store embedding dimension and number of classes.
        self.embed_dim = embed_dim
        self.n_classes = n_classes

        # MLP for embedding the time t.
        self.t_mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden)
        )

        # MLP for embedding the time interval (t - r).
        self.d_mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden)
        )

        # Optional class embedding.
        # The additional index n_classes represents the "no class" condition.
        self.cls = (
            nn.Embedding(n_classes + 1, hidden)
            if n_classes > 0
            else None
        )

        # Input projection from the data dimension to the hidden dimension.
        self.inp = nn.Linear(dim, hidden)

        # Residual blocks.
        self.blocks = nn.ModuleList([
            nn.Linear(hidden, hidden)
            for _ in range(n_blocks)
        ])

        # Output projection back to the original data dimension.
        self.out = nn.Linear(hidden, dim)

    def forward(self, z, r, t, c=None):
        """
        Forward pass of the MeanFlow network.

        Args:
            z: Input tensor of shape (B, dim).
            r: Starting time tensor of shape (B, 1).
            t: Ending time tensor of shape (B, 1).
            c: Optional class labels of shape (B,).

        Returns:
            Network output of shape (B, dim).
        """

        # Compute the time-conditioned representation.
        cond = (
            self.t_mlp(time_embedding(t, self.embed_dim))
            + self.d_mlp(time_embedding(t - r, self.embed_dim))
        )

        # Add class conditioning when class embeddings are enabled.
        if self.cls is not None:

            # Use the final embedding index for the "no class" condition.
            if c is None:
                c = torch.full(
                    (z.shape[0],),
                    self.n_classes,
                    dtype=torch.long,
                    device=z.device
                )

            cond = cond + self.cls(c)

        # Project the input into the hidden dimension.
        h = self.inp(z)

        # Apply the conditioned residual blocks.
        for block in self.blocks:
            h = h + block(F.silu(h + cond))

        # Project the final hidden representation to the output dimension.
        output = self.out(F.silu(h))

        return output

# Step 4 - flow_matching_loss
def flow_matching_loss(net, x, eps, t):
    """
    Compute the Conditional Flow Matching loss for one batch.

    Args:
        net: MeanFlowNet or another velocity prediction network.
        x: Data tensor of shape (B, D).
        eps: Noise tensor of shape (B, D).
        t: Time tensor of shape (B, 1).

    Returns:
        Scalar Flow Matching loss.
    """

    # Obtain the interpolated points and target conditional velocities.
    z, v = interpolate(x, eps, t)

    # Predict the velocity using equal time inputs (r = t).
    v_pred = net(z, t, t)

    # Compute squared error, summed over the feature dimensions.
    loss = (v_pred - v).pow(2).sum(dim=-1)

    # Average the loss across the batch.
    return loss.mean()

# Step 5 - euler_sample
def euler_sample(v_fn, eps, n_steps):
    """
    Generate samples using multi-step Euler integration.

    Args:
        v_fn: Velocity function taking (z, t) as inputs.
        eps: Initial noise tensor of shape (B, D).
        n_steps: Number of Euler integration steps.

    Returns:
        Generated samples at time t = 0.
    """

    # Start the sampling process from noise at time t = 1.
    z = eps.clone()

    # Sampling does not require gradient computation.
    with torch.no_grad():

        # Integrate the velocity field from time 1 down to time 0.
        for i in range(n_steps):

            # Compute the current time, identical for every batch element.
            t_value = 1.0 - i / n_steps

            # Create a time tensor with the same dtype and device as eps.
            t = torch.full(
                (eps.shape[0], 1),
                t_value,
                dtype=eps.dtype,
                device=eps.device
            )

            # Predict the velocity at the current point and time.
            v = v_fn(z, t)

            # Perform one Euler update towards time t = 0.
            z = z - v / n_steps

    return z

# Step 6 - average_velocity
def average_velocity(v_fn, z, r, t, n_steps=100):
    """
    Compute the average velocity between times r and t
    using numerical integration with the midpoint method.

    Args:
        v_fn: Instantaneous velocity function taking (z, t).
        z: Points at time t, of shape (B, D).
        r: Starting times, of shape (B, 1).
        t: Ending times, of shape (B, 1).
        n_steps: Number of midpoint integration steps.

    Returns:
        Average velocity tensor of shape (B, D).
    """

    with torch.no_grad():

        # Initialize the backward trajectory at time t.
        y = z.clone()
        tau = t.clone()

        # Compute the step size for each batch element.
        h = (t - r) / n_steps

        # Integrate the trajectory backwards from t to r.
        for _ in range(n_steps):

            # First velocity estimate at the current point.
            k1 = v_fn(y, tau)

            # Second velocity estimate at the midpoint.
            k2 = v_fn(
                y - 0.5 * h * k1,
                tau - 0.5 * h
            )

            # Update the position and time using the midpoint method.
            y = y - h * k2
            tau = tau - h

        # Compute the time interval.
        delta_t = t - r

        # Avoid division by zero when r equals t.
        safe_delta_t = torch.where(
            delta_t == 0,
            torch.ones_like(delta_t),
            delta_t
        )

        # Compute the average velocity from the two endpoints.
        avg_velocity = (z - y) / safe_delta_t

        # For r = t, the average velocity equals instantaneous velocity.
        instantaneous_velocity = v_fn(z, t)

        # Handle equal-time rows correctly, including mixed batches.
        result = torch.where(
            delta_t == 0,
            instantaneous_velocity,
            avg_velocity
        )

    return result

# Step 7 - sample_t_r
def sample_t_r(n, generator=None, mu=-0.4, sigma=1.0, ratio=0.25):
    """
    Sample pairs of times (r, t) for MeanFlow training.

    Two independent logit-normal times are generated per row.
    The larger time is assigned to t and the smaller to r.
    A fraction controlled by ratio keeps distinct time pairs;
    the remaining pairs have r = t.

    Args:
        n: Number of time pairs to sample.
        generator: Optional PyTorch random number generator.
        mu: Mean of the underlying normal distribution.
        sigma: Standard deviation of the underlying normal distribution.
        ratio: Fraction of rows where r and t remain different.

    Returns:
        Tuple (r, t), each of shape (n, 1).
    """

    # Draw two independent normal random samples.
    noise_1 = torch.randn(n, 1, generator=generator)
    noise_2 = torch.randn(n, 1, generator=generator)

    # Transform the normal samples into logit-normal times.
    time_1 = torch.sigmoid(mu + sigma * noise_1)
    time_2 = torch.sigmoid(mu + sigma * noise_2)

    # Sort each pair so that r <= t.
    r = torch.minimum(time_1, time_2)
    t = torch.maximum(time_1, time_2)

    # Draw one uniform random number for each row.
    random_values = torch.rand(n, 1, generator=generator)

    # Keep distinct times when the random value is below ratio.
    # Otherwise, set r equal to t.
    r = torch.where(random_values < ratio, r, t)

    return r, t

# Step 8 - meanflow_target
def meanflow_target(u_fn, z, r, t, v):
    """
    Compute the MeanFlow prediction and its regression target.

    Uses a Jacobian-vector product (JVP) to calculate the
    total derivative of u_fn along the flow path.

    Args:
        u_fn: Differentiable average velocity function u(z, r, t).
        z: Input points of shape (B, D).
        r: Starting times of shape (B, 1).
        t: Ending times of shape (B, 1).
        v: Instantaneous velocity at z, of shape (B, D).

    Returns:
        u: Predicted average velocity, retaining gradients.
        u_tgt: Detached MeanFlow regression target.
    """

    # Define the network function for the Jacobian-vector product.
    def fn(z_in, r_in, t_in):
        return u_fn(z_in, r_in, t_in)

    # Define the tangent vector along the flow path:
    # dz/dt = v, dr/dt = 0, and dt/dt = 1.
    tangent = (
        v,
        torch.zeros_like(r),
        torch.ones_like(t)
    )

    # Compute the network output and its total derivative
    # along the flow path using a Jacobian-vector product.
    u, du_dt = torch.func.jvp(
        fn,
        (z, r, t),
        tangent
    )

    # Construct the MeanFlow regression target.
    # Stop-gradient prevents gradients from flowing through the target.
    u_tgt = (v - (t - r) * du_dt).detach()

    return u, u_tgt

# Step 9 - guided_velocity
def guided_velocity(net, z, t, v, omega):
    """
    Compute the classifier-free guided velocity.

    Args:
        net: Class-conditional MeanFlow network.
        z: Input points of shape (B, D).
        t: Time tensor of shape (B, 1).
        v: Conditional velocity of shape (B, D).
        omega: Classifier-free guidance scale.

    Returns:
        Guided velocity tensor of shape (B, D).
    """

    # Compute the class-unconditional network prediction.
    # No gradients are needed because this result is part of the target.
    with torch.no_grad():
        v_uncond = net(z, t, t, None)

        # Combine conditional and unconditional velocities.
        v_guided = omega * v + (1.0 - omega) * v_uncond

    return v_guided

# Step 10 - adaptive_loss
def adaptive_loss(error, p=1.0, c=1e-3):
    """
    Compute the adaptively weighted squared L2 loss.

    Args:
        error: Regression error tensor of shape (B, ...).
        p: Exponent controlling the adaptive weighting.
        c: Small constant for numerical stability.

    Returns:
        Scalar adaptively weighted loss.
    """

    # Flatten all dimensions except the batch dimension.
    error_flat = error.reshape(error.shape[0], -1)

    # Compute the squared L2 norm of each sample's error.
    squared_norm = error_flat.pow(2).sum(dim=1)

    # Compute adaptive weights and detach them from the
    # computational graph so they act as constants during backpropagation.
    weights = (squared_norm + c).pow(-p).detach()

    # Apply the adaptive weights and average across the batch.
    loss = (weights * squared_norm).mean()

    return loss

# Step 11 - meanflow_loss
def meanflow_loss(net, x, eps, r, t, c=None, omega=1.0, p=1.0):
    """
    Compute the MeanFlow training loss for one batch.

    Args:
        net: MeanFlowNet model.
        x: Data tensor of shape (B, D).
        eps: Noise tensor of shape (B, D).
        r: Starting times of shape (B, 1).
        t: Ending times of shape (B, 1).
        c: Optional class labels of shape (B,).
        omega: Classifier-free guidance scale.
        p: Adaptive loss weighting exponent.

    Returns:
        Scalar MeanFlow training loss.
    """

    # Step 1: Interpolate between data and noise at time t.
    # Obtain the interpolated points and instantaneous velocities.
    z, v = interpolate(x, eps, t)

    # Step 2: Apply classifier-free guidance when requested.
    if omega != 1.0:
        v = guided_velocity(net, z, t, v, omega)

    # Step 3: Define the average velocity function with class conditioning.
    def u_fn(z_in, r_in, t_in):
        return net(z_in, r_in, t_in, c)

    # Compute the MeanFlow prediction and its detached regression target.
    u, u_tgt = meanflow_target(u_fn, z, r, t, v)

    # Step 4: Calculate the adaptively weighted squared regression loss.
    loss = adaptive_loss(u - u_tgt, p=p)

    return loss

# Step 12 - train_meanflow
def train_meanflow(net, data, steps, batch_size=256, lr=1e-3, ratio=0.25,
                   mu=-0.4, sigma=1.0, p=1.0, labels=None,
                   omega=1.0, drop=0.1, seed=0):
    """
    Train a MeanFlow network using the MeanFlow objective.

    Args:
        net: MeanFlowNet model to train.
        data: Training data tensor of shape (N, D).
        steps: Number of optimization steps.
        batch_size: Number of samples per training batch.
        lr: Learning rate for Adam.
        ratio: Fraction of training samples with distinct r and t.
        mu: Mean of the logit-normal time distribution.
        sigma: Standard deviation of the logit-normal distribution.
        p: Adaptive loss weighting exponent.
        labels: Optional class labels of shape (N,).
        omega: Classifier-free guidance scale.
        drop: Probability of dropping a class condition.
        seed: Random seed for reproducibility.

    Returns:
        List of training loss values as Python floats.
    """

    # Create a reproducible random number generator.
    g = torch.Generator().manual_seed(seed)

    # Initialize the Adam optimizer with the specified settings.
    optimizer = torch.optim.Adam(
        net.parameters(),
        lr=lr,
        betas=(0.9, 0.95)
    )

    # Store the loss value from each training step.
    losses = []

    # Perform the training iterations.
    for _ in range(steps):

        # 1. Randomly select a batch of training samples.
        idx = torch.randint(
            len(data),
            (batch_size,),
            generator=g
        )
        x = data[idx]

        # 2. Generate Gaussian noise matching the data batch.
        eps = torch.randn(
            x.shape,
            generator=g
        )

        # 3. Sample the two MeanFlow time variables.
        r, t = sample_t_r(
            batch_size,
            generator=g,
            mu=mu,
            sigma=sigma,
            ratio=ratio
        )

        # 4. Prepare optional class conditioning.
        if labels is None:
            c = None
        else:
            # Select the labels corresponding to the sampled data.
            c = labels[idx]

            # Randomly drop class conditions to enable unconditional training.
            drop_mask = torch.rand(
                batch_size,
                generator=g
            ) < drop

            # Replace dropped classes with the no-class embedding index.
            c = torch.where(
                drop_mask,
                torch.full_like(c, net.n_classes),
                c
            )

        # 5. Compute the MeanFlow training loss.
        loss = meanflow_loss(
            net,
            x,
            eps,
            r,
            t,
            c=c,
            omega=omega,
            p=p
        )

        # Clear gradients from the previous optimization step.
        optimizer.zero_grad()

        # Backpropagate the MeanFlow loss.
        loss.backward()

        # Update the network parameters.
        optimizer.step()

        # Record the loss as a standard Python float.
        losses.append(loss.item())

    return losses

# Step 13 - meanflow_sample
def meanflow_sample(u_fn, eps, n_steps=1):
    """
    Generate samples using the MeanFlow average-velocity model.

    Args:
        u_fn: Average-velocity function taking (z, r, t).
        eps: Initial noise tensor of shape (B, D).
        n_steps: Number of sampling intervals.

    Returns:
        Generated samples at time t = 0.
    """

    # Start from the initial noise at time t = 1.
    z = eps.clone()

    # Sampling does not require gradient computation.
    with torch.no_grad():

        # Divide the interval [0, 1] into equal sampling steps.
        for i in range(n_steps):

            # Define the current and previous time values.
            t_value = 1.0 - i / n_steps
            r_value = 1.0 - (i + 1) / n_steps

            # Create time tensors with the same batch size,
            # dtype, and device as the input noise.
            t = torch.full(
                (eps.shape[0], 1),
                t_value,
                dtype=eps.dtype,
                device=eps.device
            )

            r = torch.full(
                (eps.shape[0], 1),
                r_value,
                dtype=eps.dtype,
                device=eps.device
            )

            # Predict the average velocity between r and t.
            u = u_fn(z, r, t)

            # Move the sample backwards from time t to time r.
            z = z - (t - r) * u

    return z

# Step 14 - frechet_distance
def frechet_distance(a, b):
    """
    Compute the Fréchet distance between two Gaussian distributions
    fitted to sample sets a and b.

    Args:
        a: First sample tensor of shape (N, D).
        b: Second sample tensor of shape (M, D).

    Returns:
        Fréchet distance as a Python float.
    """

    # Convert both sample sets to float64 for numerical stability.
    a = a.to(dtype=torch.float64)
    b = b.to(dtype=torch.float64)

    # Compute the mean vectors of both sample sets.
    mu_a = a.mean(dim=0)
    mu_b = b.mean(dim=0)

    # Compute unbiased covariance matrices.
    # torch.cov expects variables along rows, hence the transpose.
    sigma_a = torch.cov(a.T)
    sigma_b = torch.cov(b.T)

    # Compute the squared Euclidean distance between the means.
    mean_diff = (mu_a - mu_b).pow(2).sum()

    # Compute the trace of each covariance matrix.
    trace_a = torch.trace(sigma_a)
    trace_b = torch.trace(sigma_b)

    # Compute the eigenvalues of the covariance matrix product.
    eigenvalues = torch.linalg.eigvals(sigma_a @ sigma_b)

    # Keep the real parts, clamp negative numerical errors to zero,
    # and sum the square roots of the eigenvalues.
    sqrt_trace = eigenvalues.real.clamp_min(0).sqrt().sum()

    # Calculate the squared Fréchet distance.
    distance_squared = (
        mean_diff
        + trace_a
        + trace_b
        - 2.0 * sqrt_trace
    )

    # Clamp tiny negative values caused by floating-point roundoff.
    distance_squared = distance_squared.clamp_min(0.0)

    # Return the result as a standard Python float.
    return distance_squared.item()

