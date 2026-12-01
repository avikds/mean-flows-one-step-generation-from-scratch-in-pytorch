"""
Mean Flows: One-step Generation from Scratch in PyTorch scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Mean Flows: One-step Generation from Scratch in PyTorch (Geng, Deng, Bai, Kolter and He, 2025).

Story: on eight Gaussian blobs, where the true velocity field is known in closed form, watch the Euler
sampler need many steps and the true average velocity need one; train Flow Matching and MeanFlow with the
same small network and compare what each gives in one evaluation; see what the adaptive loss weight does in
two dimensions; then train a class-conditional MeanFlow on 8 x 8 handwritten digits, with and without
guidance in the target, and print digits drawn in a single evaluation. The paper trains Transformers of up
to 676M parameters on ImageNet latents for hundreds of epochs and scores them with FID; this script trains
MLPs of about 30k to 110k parameters for a few thousand steps on one CPU and scores them with a Frechet
distance on raw coordinates, so its numbers show the method working, not the paper's values.
"""
import copy
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def ring_means(k=8, radius=2.0):
    """The centres of the toy data: k points spread evenly on a circle of the given radius, shape (k, 2)."""
    ang = 2 * math.pi * torch.arange(k, dtype=torch.float32) / k
    return radius * torch.stack([torch.cos(ang), torch.sin(ang)], dim=1)


def sample_ring(n, generator=None, means=None, std=0.2):
    """n points of the toy data: pick one of the centres at random, add Gaussian noise of the given std.

    Returns (x, k): x of shape (n, 2) and the index k of the centre each point came from, shape (n,)."""
    means = ring_means() if means is None else means
    k = torch.randint(len(means), (n,), generator=generator)
    return means[k] + std * torch.randn(n, means.shape[1], generator=generator), k


def ring_velocity(z, t, means=None, std=0.2):
    """The exact marginal velocity v(z, t) of the path z_t = (1 - t) x + t eps when x is the toy data
    (a mixture of Gaussians with the given centres and std) and eps is standard normal noise.

    z has shape (B, 2) and t shape (B, 1). For data from one centre m, z_t is Gaussian with mean (1 - t) m and
    variance s2 = (1 - t)^2 std^2 + t^2, and the average of eps - x over the pairs that pass through z is
    (t - (1 - t) std^2) / s2 * (z - (1 - t) m) - m. The marginal velocity averages that over the centres, each
    weighted by how likely it is to have produced z. No network is involved."""
    means = ring_means() if means is None else means
    means = means.to(z.dtype)
    s2 = (1 - t) ** 2 * std ** 2 + t ** 2
    diff = z[:, None, :] - (1 - t)[:, None, :] * means[None]
    w = torch.softmax(-(diff ** 2).sum(-1) / (2 * s2), dim=1)
    coef = (t - (1 - t) * std ** 2) / s2
    return ((coef[:, None, :] * diff - means[None]) * w[..., None]).sum(1)


def ring_report(x, means=None, std=0.2):
    """How well samples x of shape (n, 2) land on the toy data: (the fraction within 3 std of a centre,
    the number of centres that have at least one such sample)."""
    means = ring_means() if means is None else means
    near, k = torch.cdist(x, means).min(1)
    on = near < 3 * std
    return on.float().mean().item(), len(set(k[on].tolist()))


def load_digits(n_test=500):
    """The 1,797 handwritten digits of scikit-learn (8 x 8 grey images) as vectors of 64 numbers in [-1, 1].

    Returns (x_train, y_train, x_test, y_test): float32 images of shape (n, 64) and int64 labels 0..9. The last
    n_test images are the test set."""
    import dml_data
    d = dml_data.load("sklearn-digits")
    x = torch.tensor(d.data / 8.0 - 1.0, dtype=torch.float32)
    y = torch.tensor(d.target, dtype=torch.long)
    return x[:-n_test], y[:-n_test], x[-n_test:], y[-n_test:]


def show_digits(x, per_row=10):
    """Text picture of digit vectors x of shape (n, 64): darker characters for larger values, per_row images a row."""
    shades = " .:-=+*#%@"
    img = ((x.reshape(-1, 8, 8).clamp(-1, 1) + 1) / 2 * (len(shades) - 1)).round().long()
    rows = []
    for start in range(0, len(img), per_row):
        block = img[start:start + per_row]
        for line in range(8):
            rows.append("    " + "  ".join("".join(shades[v] for v in im[line].tolist()) for im in block))
        rows.append("")
    return "\n".join(rows[:-1])


PAPER_RATIO = {0.0: 328.91, 0.25: 61.06, 0.5: 63.14, 1.0: 67.32}      # 1-NFE FID on ImageNet by share of r != t
PAPER_P = {0.0: 79.75, 0.5: 63.98, 1.0: 61.06}                        # by the power p of the adaptive weight
PAPER_OMEGA = {1.0: 61.06, 2.0: 20.15, 3.0: 15.53}                    # by guidance scale
RING_STEPS, RING_BATCH, RING_HIDDEN = 1800, 256, 64
DIGIT_STEPS, DIGIT_BATCH, DIGIT_HIDDEN = 1200, 128, 128


def section(title, t0):
    print(f"\n{title}   [{time.time() - t0:.0f}s]")


def ring_row(x, ref):
    on, modes = ring_report(x)
    return f"{100 * on:5.1f}% on a blob, {modes} of 8 blobs, Frechet {frechet_distance(x, ref):6.3f}"


def main():
    t0 = time.time()
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(0)
    data, _ = sample_ring(20000, g)
    ref, _ = sample_ring(4000, g)
    eps = torch.randn(4000, 2, generator=g)
    one, zero = torch.ones(4000, 1), torch.zeros(4000, 1)
    print("Toy data: eight Gaussian blobs (std 0.2) on a ring of radius 2. 'On a blob' = within 3 std of a centre.")
    print(f"    a fresh draw of the data itself: {ring_row(ref, data[:4000])}")

    # ---- 1. The exact fields, no network ----
    section("[1] The exact marginal velocity v (closed form) and its average velocity u (by integration): no network", t0)
    for n in (1, 2, 8, 32, 100):
        print(f"    Euler with the true v, {n:3d} steps: {ring_row(euler_sample(ring_velocity, eps, n), ref)}")
    u_true = average_velocity(ring_velocity, eps, zero, one, 100)
    print(f"    one step with the true u(eps, 0, 1): {ring_row(eps - u_true, ref)}")
    print("    One Euler step puts every sample on the mean of the data: v(eps, 1) = eps - E[x]. The paths of the true")
    print("    field are curved, so this is not a network error. The average velocity makes the same jump exactly.")

    # ---- 2. Flow Matching and MeanFlow with the same network ----
    section(f"[2] Flow Matching and MeanFlow, same network (hidden {RING_HIDDEN}), {RING_STEPS:,} steps of {RING_BATCH},"
            " squared L2 loss (p = 0)", t0)
    nets, summary = {}, {}
    for ratio in (0.0, 0.25, 1.0):
        torch.manual_seed(0)
        net = MeanFlowNet(2, hidden=RING_HIDDEN)
        t1 = time.time()
        train_meanflow(net, data, RING_STEPS, RING_BATCH, lr=1e-3, ratio=ratio, p=0.0, seed=0)
        nets[ratio] = net
        name = "Flow Matching (r = t always)" if ratio == 0 else f"MeanFlow, r != t on {100 * ratio:.0f}% of the samples"
        with torch.no_grad():
            u_err = ((net(eps, zero, one) - u_true) ** 2).sum(1).mean().item()
            fm = flow_matching_loss(net, ref, eps, torch.rand(4000, 1, generator=torch.Generator().manual_seed(1))).item()
        print(f"  {name}   (trained in {time.time() - t1:.0f}s; {sum(p.numel() for p in net.parameters()):,} parameters)")
        summary[ratio] = (ring_report(meanflow_sample(net, eps, 1))[0], u_err)
        for n in (1, 2, 4):
            print(f"    u_theta, {n} evaluation{'s' if n > 1 else ' '}        : {ring_row(meanflow_sample(net, eps, n), ref)}")
        for n in (1, 32):
            print(f"    Euler on u_theta(z, t, t), {n:2d} steps: {ring_row(euler_sample(lambda z, t: net(z, t, t), eps, n), ref)}")
        print(f"    error of u_theta(eps, 0, 1) against the true u: {u_err:.3f}   held-out Flow Matching loss at r = t: {fm:.3f}")
        print(f"    paper, ImageNet 1-NFE FID at this share of r != t: {PAPER_RATIO[ratio]}")
    print("    Read: with r = t only, the network has learned v, and its one evaluation lands on the mean, like the exact v")
    print("    in [1]. Trained on some r < t, the same network lands samples on the blobs in one evaluation, and its")
    print("    u_theta(eps, 0, 1) is far closer to the true average velocity.")

    # ---- 3. The adaptive weight in two dimensions ----
    section("[3] The adaptive loss weight on the ring: MeanFlow, r != t on 25%, p = 1 (the paper's default), same steps", t0)
    torch.manual_seed(0)
    net_p1 = MeanFlowNet(2, hidden=RING_HIDDEN)
    train_meanflow(net_p1, data, RING_STEPS, RING_BATCH, lr=1e-3, ratio=0.25, p=1.0, seed=0)
    with torch.no_grad():
        u_err = ((net_p1(eps, zero, one) - u_true) ** 2).sum(1).mean().item()
    print(f"    p = 1: u_theta, 1 evaluation: {ring_row(meanflow_sample(net_p1, eps, 1), ref)}")
    print(f"    p = 1: error of u_theta(eps, 0, 1) against the true u: {u_err:.3f}")
    print(f"    p = 0, from [2]: {100 * summary[0.25][0]:.1f}% on a blob, error against the true u {summary[0.25][1]:.3f}")
    print(f"    paper, ImageNet 1-NFE FID: p = 0 {PAPER_P[0.0]}, p = 0.5 {PAPER_P[0.5]}, p = 1 {PAPER_P[1.0]}")
    print("    Read: the two losses do not have the same minimiser. The squared loss (p = 0) is minimised by the mean of")
    print("    the targets, and the true u is such a mean. With p = 1 each sample pulls with about the same strength")
    print("    whatever its error, so the fit is drawn towards where most targets are. In 2 dimensions that can put more")
    print("    samples on a blob without bringing u_theta closer to the true u: compare the two rows above. The paper")
    print("    finds p = 1 best on ImageNet latents, and the 64-dimensional digits below use it.")

    # ---- 4. The cost of the JVP ----
    section("[4] What the Jacobian-vector product costs", t0)
    net = nets[0.25]
    x, e = data[:RING_BATCH], eps[:RING_BATCH]
    r, t = sample_t_r(RING_BATCH, torch.Generator().manual_seed(2), ratio=1.0)
    cost = {}
    for name, fn in (("Flow Matching loss", lambda: flow_matching_loss(net, x, e, t)),
                     ("MeanFlow loss", lambda: meanflow_loss(net, x, e, r, t, p=0.0))):
        t1 = time.time()
        for _ in range(30):
            net.zero_grad()
            fn().backward()
        cost[name] = (time.time() - t1) / 30
        print(f"    {name:18s} forward + backward: {1000 * cost[name]:.1f} ms per batch")
    print(f"    ratio {cost['MeanFlow loss'] / cost['Flow Matching loss']:.1f}x. The paper measures 0.045 against 0.052 s per iteration"
          " (16% more) for a Transformer in JAX;")
    print("    forward mode on a small PyTorch MLP on one CPU core is dominated by per-operation overhead and costs more.")

    # ---- 5. Digits ----
    x_train, y_train, x_test, y_test = load_digits()
    centres = torch.stack([x_train[y_train == k].mean(0) for k in range(10)])
    agree = lambda x, lab: (torch.cdist(x, centres).argmin(1) == lab).float().mean().item()
    noise = torch.randn(2000, 64, generator=torch.Generator().manual_seed(3))
    lab = torch.arange(2000) % 10
    section(f"[5] Class-conditional MeanFlow on 8 x 8 digits ({len(x_train):,} training images, 64 numbers each):"
            f" hidden {DIGIT_HIDDEN}, {DIGIT_STEPS:,} steps of {DIGIT_BATCH}, r != t on 75%, p = 1, class dropped on 10%", t0)
    print(f"    reference: Frechet distance between training and test digits {frechet_distance(x_train, x_test):.2f};"
          f" test digits nearest to their own class mean: {100 * agree(x_test, y_test):.0f}%")
    shown = {}
    for omega in (1.0, 2.0):
        torch.manual_seed(0)
        net = MeanFlowNet(64, hidden=DIGIT_HIDDEN, n_classes=10)
        t1 = time.time()
        train_meanflow(net, x_train, DIGIT_STEPS, DIGIT_BATCH, lr=1e-3, ratio=0.75, p=1.0, labels=y_train, omega=omega, seed=0)
        print(f"  guidance scale omega = {omega:g} in the target   (trained in {time.time() - t1:.0f}s;"
              f" {sum(p.numel() for p in net.parameters()):,} parameters)")
        for n in (1, 2):
            xs = meanflow_sample(lambda z, r, t: net(z, r, t, lab), noise, n)
            print(f"    u_theta, {n} evaluation{'s' if n > 1 else ' '}        : Frechet to test digits {frechet_distance(xs, x_test):5.2f},"
                  f" nearest class mean is the requested class: {100 * agree(xs, lab):5.1f}%")
        for n in (1, 32):
            xs = euler_sample(lambda z, t: net(z, t, t, lab), noise, n)
            print(f"    Euler on u_theta(z, t, t), {n:2d} steps: Frechet to test digits {frechet_distance(xs, x_test):5.2f},"
                  f" nearest class mean is the requested class: {100 * agree(xs, lab):5.1f}%")
        print(f"    paper, ImageNet 1-NFE FID at omega = {omega:g}: {PAPER_OMEGA[omega]}")
        shown[omega] = meanflow_sample(lambda z, r, t: net(z, r, t, torch.arange(10)), noise[:10], 1)
    print("\n    One evaluation each, classes 0 to 9, omega = 1:")
    print(show_digits(shown[1.0]))
    print("\n    The same noise, omega = 2:")
    print(show_digits(shown[2.0]))

    section("What matches the paper and what does not", t0)
    print("    Matches: with r = t only (Flow Matching) one evaluation fails, and training on some r < t makes it work, with")
    print("    the JVP tangent (v, 0, 1) and a stop-gradient as the only extra machinery.")
    print("    Does not match, or is not tested: (a) the paper's best share of r != t is 25% and 100% is worse (61.06")
    print("    against 67.32). Compare the two MeanFlow blocks of [2]: a short run on a 2-D toy need not show that")
    print("    ordering, and ours has not in our runs. The digits use 75%, the paper's CIFAR-10 setting.")
    print("    (b) The paper's guidance lowers FID a lot; here omega = 2 makes samples match their class mean more often")
    print("    and raises the Frechet distance, which on raw pixels mostly rewards matching the spread of the data.")
    print("    (c) The Frechet numbers are on raw coordinates, not Inception features: they are not FID. (d) No EMA of the")
    print("    weights, no improved guidance mix, MLPs in place of Transformers, a few thousand steps, and a time embedding")
    print("    with scale 10 where large models commonly use about 1000.")
    print(f"\nTotal time {time.time() - t0:.0f}s")


main()

