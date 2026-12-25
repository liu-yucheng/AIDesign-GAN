# Flow Matching Research Notes

This note summarizes the flow matching literature downloaded to `.refs/fm/related-works/` and the technique
combination selected for the `aid_in.libs.fm` subpackage.

# Source Corpus

The corpus contains 16 papers and preprints verified through the arXiv PDF archives.

- Liu, Gong, and Liu (2022). Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow.
  arXiv:2209.03003.
- Lipman, Chen, Ben-Hamu, Nickel, and Le (2022). Flow Matching for Generative Modeling. arXiv:2210.02747.
- Albergo and Vanden-Eijnden (2022). Stochastic Interpolants: A Unifying Framework for Understanding and
  Generative Modeling. arXiv:2209.15571.
- Tong, Fatras, Malkin, Huguet, Zhang, Rector-Brooks, Wolf, and Bengio (2023). Improving and Generalizing
  Flow-Based Generative Models with Minibatch Optimal Transport. arXiv:2302.00482.
- Pooladian, Ben-Hamu, Domingo-Enrich, Amos, Lipman, and Chen (2023). Multisample Flow Matching: Straightening
  Flows with Minibatch Couplings. arXiv:2304.14772.
- Liu, Gong, and Liu (2023). InstaFlow: One Step is Enough for High-Quality Diffusion-Based Text-to-Image
  Generation. arXiv:2309.06380.
- Ma, Goldstein, Albergo, Boffi, Vanden-Eijnden, and Xie (2024). SiT: Exploring Flow and Diffusion-based Generative
  Models with Scalable Interpolant Transformers. arXiv:2401.08740.
- Esser et al. (2024). Scaling Rectified Flow Transformers for High-Resolution Image Synthesis. arXiv:2403.03206.
- Lipman et al. (2024). Flow Matching Guide and Code. arXiv:2412.06264.
- Ma et al. (2025). NAMI: Efficient Image Generation via Bridged Progressive Rectified Flow Transformers.
  arXiv:2503.09242.
- Geng, Deng, Bai, Kolter, and He (2025). Mean Flows for One-step Generative Modeling. arXiv:2505.13447.
- Li and He (2025). Back to Basics: Let Denoising Generative Models Denoise. arXiv:2511.13720.
- Gupta and Taiwade (2025). Efficiency vs. Fidelity: A Comparative Analysis of Diffusion Probabilistic Models and
  Flow Matching on Low-Resource Hardware. arXiv:2511.19379.
- Mirafzali and Marinescu (2026). Geometry and Stochastic Analysis of Flow and Diffusion Models: A Survey.
  arXiv:2611.12107.
- Zirvi, Chen, Wetzstein, and Guibas (2026). Learning Anisotropic Prediction Targets for Flow Models.
  arXiv:2611.17767.
- Bondar and Babenko (2026). Velocity-Profile Rescheduling of Pretrained Flow-Matching Image Generators at Small Step
  Budgets. arXiv:2612.24199.

# Key Findings

## Conditional Flow Matching Objective

Flow matching trains a time-dependent velocity field by simulation-free regression on conditional velocities.
The linear interpolant `x_t = (1 - t) * noise + t * data` with target velocity `data - noise` gives straight
conditional paths and the lowest kinetic-energy bound among common Gaussian paths (Lipman et al., 2022; Liu et al.,
2022; Tong et al., 2023).
The optimal-transport conditional flow matching (OT-CFM) formulation supplies a stable regression objective with
deterministic inference (Tong et al., 2023).
The marginalization identity shows that regressing conditional velocities learns the marginal velocity field, and
sampling reduces to integrating an ordinary differential equation from noise time zero to data time one
(Lipman et al., 2024).

## Time Sampling and Time Shift

Stable Diffusion 3 found that rectified flow with logit-normal time sampling and a resolution-dependent shift
consistently ranked above diffusion formulations and uniform time sampling (Esser et al., 2024).
Logit-normal sampling puts more weight on intermediate times where the path is most informative.
The shift formula `t' = s * t / (1 + (s - 1) * t)` keeps the endpoints and moves mass toward the data end for
larger resolutions.
For 32 by 32 pixel textures the default shift stays at 1.0, and the configuration keeps the shift available for
larger resolutions.

## Architecture

Scalable Interpolant Transformers (SiT) showed that the flow matching objective improves over diffusion on an
identical Diffusion Transformer backbone (Ma et al., 2024).
The existing MDT Diffusion Transformer in `aid_in.libs.dit` already provides the customized design used by this
repository: AdaLN-Zero modulation from Peebles and Xie (2022), Full Attention Residuals from Kimi Team (2026),
zero-initialized modulation and output layers, and n-dimensional linear interpolation for shape matching.
The flow matching model reuses these modules as a velocity predictor and keeps the same zero-initialized output
layer so that each decoder block starts as the identity map.
The model operates directly on pixels without a tokenizer, which follows the pixel-space argument of Li and He
(2025) for small image data.

## Training Recipe

The corpus supports four practical additions for limited compute:

- Exponential moving average (EMA) weights improve sample quality in DiT, SiT, and JiT evaluations
  (Peebles and Xie, 2022; Ma et al., 2024; Li and He, 2025).
  The implementation keeps raw weights for optimization and EMA weights for sampling, previews, and export.
- A cosine learning rate schedule with a short warmup lowers the final loss variance over a 50 to 60 epoch run.
- Low-resource comparison shows near-straight flow matching trajectories and a small efficiency frontier near ten
  evaluations, with Euler integration adequate on smooth paths (Gupta and Taiwade, 2025).
- The ease-in-out integration profile reduces the step count needed for complete images in velocity-profile
  rescheduling (Bondar and Babenko, 2026), so the sampler exposes both `linear` and `ease_in_out` profiles plus
  first-order `euler` and second-order `heun` solvers.

## Alternatives Not Selected

- Minibatch optimal transport couplings can straighten flows further (Tong et al., 2023; Pooladian et al., 2023),
  but the assignment cost and the small batch regime make the gain uncertain for 32 by 32 texture patches.
  The independent coupling remains the proven default of SD3 and SiT.
- Reflow and one-step distillation (Liu et al., 2023; Geng et al., 2025) need a second training stage.
  The available training budget is reserved for the main flow matching run.
- Learnable anisotropic prediction targets (Zirvi et al., 2026) require an additional learned basis and optimizer.
  The standard velocity target is well conditioned for a small pixel space and is kept for stability.

# Selected Technique Combination

The `aid_in.libs.fm` implementation combines the following techniques.

1. Optimal-transport conditional flow matching with a linear interpolant and velocity prediction.
2. Logit-normal time sampling with a configurable time shift.
3. An MDT Diffusion Transformer velocity predictor with AdaLN-Zero, Full Attention Residuals, and linear interpolation.
4. Raw and exponential moving average weights saved together in each epoch checkpoint.
5. Cosine learning rate schedule with warmup and a minimum learning rate ratio.
6. Deterministic ODE sampling with Euler or Heun solvers and linear or ease-in-out time profiles.
7. Evaluation metrics written beside the lossless comparison figure in the `Evaluation` folder.

# References

The full bibliographic details are in the downloaded PDF file names and in the references of
[the algorithm documentation](algorithms.md).
