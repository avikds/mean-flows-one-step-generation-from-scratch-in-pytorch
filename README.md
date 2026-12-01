# Mean Flows: One-step Generation from Scratch in PyTorch

Mean Flows for One-step Generative Modeling (Geng, Deng, Bai, Kolter and He, 2025), rebuilt in PyTorch on one CPU. Start with the baseline the paper starts from: Flow Matching, a network that learns the instantaneous velocity of a path from noise to data and a sampler that follows it in many Euler steps. Then build MeanFlow: the average velocity between two times, computed exactly for a toy field, the sampler of the two times (r, t), the training target from the MeanFlow Identity with its Jacobian-vector product and stop-gradient, classifier-free guidance folded into the target, the adaptive loss weight, and sampling in one or two network evaluations. The final script trains both models with the same network on eight Gaussian blobs, where the true average velocity can be computed, and compares their one-step samples; it then trains a class-conditional MeanFlow on 8 x 8 handwritten digits and prints the digits it draws in a single evaluation. Our numbers are printed next to the paper's ImageNet ablations, with every place the small run differs stated plainly.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** interpolate
- [x] **2.** time_embedding
- [x] **3.** MeanFlowNet
- [x] **4.** flow_matching_loss
- [x] **5.** euler_sample
- [x] **6.** average_velocity
- [x] **7.** sample_t_r
- [x] **8.** meanflow_target
- [x] **9.** guided_velocity
- [x] **10.** adaptive_loss
- [x] **11.** meanflow_loss
- [x] **12.** train_meanflow
- [x] **13.** meanflow_sample
- [x] **14.** frechet_distance

## Results

```
Toy data: eight Gaussian blobs (std 0.2) on a ring of radius 2. 'On a blob' = within 3 std of a centre.
    a fresh draw of the data itself:  98.8% on a blob, 8 of 8 blobs, Frechet  0.007

[1] The exact marginal velocity v (closed form) and its average velocity u (by integration): no network   [0s]
    Euler with the true v,   1 steps:   0.0% on a blob, 0 of 8 blobs, Frechet  4.082
    Euler with the true v,   2 steps:  34.7% on a blob, 8 of 8 blobs, Frechet  0.368
    Euler with the true v,   8 steps:  96.3% on a blob, 8 of 8 blobs, Frechet  0.010
    Euler with the true v,  32 steps:  98.5% on a blob, 8 of 8 blobs, Frechet  0.003
    Euler with the true v, 100 steps:  98.7% on a blob, 8 of 8 blobs, Frechet  0.003
    one step with the true u(eps, 0, 1):  98.8% on a blob, 8 of 8 blobs, Frechet  0.003
    One Euler step puts every sample on the mean of the data: v(eps, 1) = eps - E[x]. The paths of the true
    field are curved, so this is not a network error. The average velocity makes the same jump exactly.

[2] Flow Matching and MeanFlow, same network (hidden 64), 1,800 steps of 256, squared L2 loss (p = 0)   [1s]
  Flow Matching (r = t always)   (trained in 16s; 25,346 parameters)
    u_theta, 1 evaluation         :   0.0% on a blob, 0 of 8 blobs, Frechet  2.820
    u_theta, 2 evaluations        :  43.7% on a blob, 8 of 8 blobs, Frechet  0.287
    u_theta, 4 evaluations        :  79.4% on a blob, 8 of 8 blobs, Frechet  0.043
    Euler on u_theta(z, t, t),  1 steps:   0.0% on a blob, 0 of 8 blobs, Frechet  2.782
    Euler on u_theta(z, t, t), 32 steps:  91.2% on a blob, 8 of 8 blobs, Frechet  0.015
    error of u_theta(eps, 0, 1) against the true u: 3.001   held-out Flow Matching loss at r = t: 3.860
    paper, ImageNet 1-NFE FID at this share of r != t: 328.91
  MeanFlow, r != t on 25% of the samples   (trained in 15s; 25,346 parameters)
    u_theta, 1 evaluation         :  60.3% on a blob, 8 of 8 blobs, Frechet  0.216
    u_theta, 2 evaluations        :  86.8% on a blob, 8 of 8 blobs, Frechet  0.012
    u_theta, 4 evaluations        :  87.3% on a blob, 8 of 8 blobs, Frechet  0.013
    Euler on u_theta(z, t, t),  1 steps:   0.0% on a blob, 0 of 8 blobs, Frechet  2.859
    Euler on u_theta(z, t, t), 32 steps:  89.6% on a blob, 8 of 8 blobs, Frechet  0.019
    error of u_theta(eps, 0, 1) against the true u: 0.324   held-out Flow Matching loss at r = t: 3.869
    paper, ImageNet 1-NFE FID at this share of r != t: 61.06
  MeanFlow, r != t on 100% of the samples   (trained in 13s; 25,346 parameters)
    u_theta, 1 evaluation         :  77.6% on a blob, 8 of 8 blobs, Frechet  0.042
    u_theta, 2 evaluations        :  83.5% on a blob, 8 of 8 blobs, Frechet  0.005
    u_theta, 4 evaluations        :  83.7% on a blob, 8 of 8 blobs, Frechet  0.011
    Euler on u_theta(z, t, t),  1 steps:   0.3% on a blob, 3 of 8 blobs, Frechet  2.681
    Euler on u_theta(z, t, t), 32 steps:  85.9% on a blob, 8 of 8 blobs, Frechet  0.021
    error of u_theta(eps, 0, 1) against the true u: 0.119   held-out Flow Matching loss at r = t: 3.945
    paper, ImageNet 1-NFE FID at this share of r != t: 67.32
    Read: with r = t only, the network has learned v, and its one evaluation lands on the mean, like the exact v
    in [1]. Trained on some r < t, the same network lands samples on the blobs in one evaluation, and its
    u_theta(eps, 0, 1) is far closer to the true average velocity.

[3] The adaptive loss weight on the ring: MeanFlow, r != t on 25%, p = 1 (the paper's default), same steps   [46s]
    p = 1: u_theta, 1 evaluation:  91.9% on a blob, 8 of 8 blobs, Frechet  0.021
    p = 1: error of u_theta(eps, 0, 1) against the true u: 0.175
    p = 0, from [2]: 60.3% on a blob, error against the true u 0.324
    paper, ImageNet 1-NFE FID: p = 0 79.75, p = 0.5 63.98, p = 1 61.06
    Read: the two losses do not have the same minimiser. The squared loss (p = 0) is minimised by the mean of
    the targets, and the true u is such a mean. With p = 1 each sample pulls with about the same strength
    whatever its error, so the fit is drawn towards where most targets are. In 2 dimensions that can put more
    samples on a blob without bringing u_theta closer to the true u: compare the two rows above. The paper
    finds p = 1 best on ImageNet latents, and the 64-dimensional digits below use it.

[4] What the Jacobian-vector product costs   [62s]
    Flow Matching loss forward + backward: 1.1 ms per batch
    MeanFlow loss      forward + backward: 4.6 ms per batch
    ratio 4.3x. The paper measures 0.045 against 0.052 s per iteration (16% more) for a Transformer in JAX;
    forward mode on a small PyTorch MLP on one CPU core is dominated by per-operation overhead and costs more.

[5] Class-conditional MeanFlow on 8 x 8 digits (1,297 training images, 64 numbers each): hidden 128, 1,200 steps of 128, r != t on 75%, p = 1, class dropped on 10%   [64s]
    reference: Frechet distance between training and test digits 0.97; test digits nearest to their own class mean: 87%
  guidance scale omega = 1 in the target   (trained in 11s; 108,992 parameters)
    u_theta, 1 evaluation         : Frechet to test digits  2.63, nearest class mean is the requested class:  98.7%
    u_theta, 2 evaluations        : Frechet to test digits  2.13, nearest class mean is the requested class:  97.6%
    Euler on u_theta(z, t, t),  1 steps: Frechet to test digits  4.07, nearest class mean is the requested class:  99.8%
    Euler on u_theta(z, t, t), 32 steps: Frechet to test digits  2.87, nearest class mean is the requested class:  96.5%
    paper, ImageNet 1-NFE FID at omega = 1: 61.06
  guidance scale omega = 2 in the target   (trained in 13s; 108,992 parameters)
    u_theta, 1 evaluation         : Frechet to test digits  8.15, nearest class mean is the requested class:  99.8%
    u_theta, 2 evaluations        : Frechet to test digits  5.92, nearest class mean is the requested class:  99.7%
    Euler on u_theta(z, t, t),  1 steps: Frechet to test digits 15.64, nearest class mean is the requested class:  99.9%
    Euler on u_theta(z, t, t), 32 steps: Frechet to test digits  6.81, nearest class mean is the requested class:  99.6%
    paper, ImageNet 1-NFE FID at omega = 2: 20.15

    One evaluation each, classes 0 to 9, omega = 1:
    ...%#. -    :=*=    - *#+  -   .=%@+.     .-#     :.+@*-       ##-..  ..=#@#-:   .:%@-..    .%+
    :.@### .  ..:=@* .   .@@@     ::+%%@..   .:%*. :   -@*#: :    -@=:-    :=##*-.   .#@#*.:  : ##%=
     +%..#:   . :@@#     :%-%     .  -*@..    =+=-:.   +%--:.    .%+  ::    .:=+:   :-%+=*.:   :=:-@.
     +%..#=   ..+@@*..  -- .=:    .. +@=:   :.@+-%:.   +@#*=:    -@:-:..    -*%#-   : *#*       =**@:
     =% .*#   .-=*#+.   :   #.     ..+@%:    *@###-:  ..*.*#:.  ..###@:.  ::+##*:   :.*@+ :.  . -+*#=
    :.#. *=.   .=+*+:.  -  #*=..   . .=%:    :**%*-   . :  @-.   .@+=*#.  .-*#*..   .=@#=+.   .  . #*.
     .*#+*:    :++@#      -@%+#:  :.:=+@:   .:..#= :  .:+:+@=    .+%+-#:  :.=@-  .  .:@=++    : -==@@
    :.-%*:      :=%*     .*#@%@-   .*#%-    .. +*       +@@*.    . *%#=   . -#      . +%%=.   ...#@%..

    The same noise, omega = 2:
    ...%#  -    .:%=.   - #@-  =  ..=@@*.    .  %     -:*%**.    . %#. .   :=%@@+:   :-#@=::  . :%+ .
    - @#%#    .  *@% .   -@@@  .  :-+%%@:      #*  :  :-@*=-.:    -@.      :=#%%=.   .%%#@=:  :.@*%#.
     +@: %-.  .  @@@     =+:@     .  .*@ .    -@= ::  .*@-: :.    @#   -      +#:   -:@++@-:   :+.+@
     *@  #+   .:=@@*:.  -- .%     .  =% .   .:@+:%-:   *@@*+:    -@:        .=@@=   : *@+  .   .-%#@:
     *@  +@.  .-*#%+ .  -  :%  .     -@@:    @@%%@*-  .:+ +@..  -.@@%%.   .:#@@#=   . #@+ ..  : :=-@*.
    ::@  %=.   :-#@=    =  @+  :   -  =@+:   +%@@@=        %=.   .@#.+@-  .-*@# .   .+@##+    .    #%
      @%+@.   .:-+@*     .+@**#.  -. --@:   ::  @- -  ::= **-    :%@:=@-  -. @   .  :-@ #+    : - :%@
    .:-%#.       .@+     :%#@@@-   .#%@:        %     . #@@=.    : +@@*     =+       .+%@:    -:.+%# .

What matches the paper and what does not   [90s]
    Matches: with r = t only (Flow Matching) one evaluation fails, and training on some r < t makes it work, with
    the JVP tangent (v, 0, 1) and a stop-gradient as the only extra machinery.
    Does not match, or is not tested: (a) the paper's best share of r != t is 25% and 100% is worse (61.06
    against 67.32). Compare the two MeanFlow blocks of [2]: a short run on a 2-D toy need not show that
    ordering, and ours has not in our runs. The digits use 75%, the paper's CIFAR-10 setting.
    (b) The paper's guidance lowers FID a lot; here omega = 2 makes samples match their class mean more often
    and raises the Frechet distance, which on raw pixels mostly rewards matching the spread of the data.
    (c) The Frechet numbers are on raw coordinates, not Inception features: they are not FID. (d) No EMA of the
    weights, no improved guidance mix, MLPs in place of Transformers, a few thousand steps, and a time embedding
    with scale 10 where large models commonly use about 1000.

Total time 90s
```
