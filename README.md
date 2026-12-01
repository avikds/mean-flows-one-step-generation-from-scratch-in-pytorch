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

---

Built on Deep-ML.
