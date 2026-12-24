# AIDesign-In-Modeling Algorithms

This document describes the algorithms of the GAN, DDPM, and DiT model groups.

# GAN Algorithms

# Fair Predictive Alternating SGD

`fair_pred_alt_sgd_algo` combines the fair loss functions with predictive alternating stochastic gradient descent.

# Fair Losses

The fair loss objective has the following design:

- It extends the classic adversarial loss in [1].
- It extends the Wasserstein metric loss in [3].
- It adds a cluster loss with tunable slopes.
- It uses tunable weights for the classic and cluster terms.

## Discriminator Fair Loss

$$
\begin{array}{l}
  FairLoss(D) = DXFactor(D) * ClassicLoss(D, X) \\
    \qquad + DGZFactor(D) * ClassicLoss(D, G(Z)) \\
    \qquad + ClusterDXFactor(D) * ClusterLoss(D, X) \\
    \qquad + ClusterDGZFactor(D) * ClusterLoss(D, G(Z))
\end{array}
$$

$$
\begin{array}{l}
  ClassicLoss(D, X) = BCELoss(D(X), RealLabel(D)) = - \log(D(X)) \\
  ClassicLoss(D, G(Z)) = BCELoss(D(G(Z)), FakeLabel(D)) = - \log(1 - D(G(Z)))
\end{array}
$$

$$
\begin{array}{l}
  ClusterLoss(D, X) = 50 + 25 * ( \\
    \qquad Softsign(Logit(RealLabel(D), \epsilon)) \\
    \qquad - Softsign(Logit(D(X), \epsilon)) \\
  ) \\
  ClusterLoss(D, G(Z)) = 50 + 25 * ( \\
    \qquad Softsign(Logit(D(G(Z)), \epsilon)) \\
    \qquad - Softsign(Logit(FakeLabel(D), \epsilon)) \\
  )
\end{array}
$$

## Generator Fair Loss

$$
\begin{array}{l}
  FairLoss(G) = DXFactor(G) * ClassicLoss(G, X) \\
    \qquad + DGZFactor(G) * ClassicLoss(G, G(Z)) \\
    \qquad + ClusterDXFactor(G) * ClusterLoss(G, X) \\
    \qquad + ClusterDGZFactor(G) * ClusterLoss(G, G(Z))
\end{array}
$$

$$
\begin{array}{l}
  ClassicLoss(G, X) = BCELoss(D(X), RealLabel(G)) = - \log(1 - D(X)) \\
  ClassicLoss(G, G(Z)) = BCELoss(D(G(Z)), FakeLabel(G)) = - \log(D(G(Z)))
\end{array}
$$

$$
\begin{array}{l}
  ClusterLoss(G, X) = 50 + 25 * ( \\
    \qquad Softsign(Logit(D(X), \epsilon)) \\
    \qquad - Softsign(Logit(RealLabel(G), \epsilon)) \\
  ) \\
  ClusterLoss(G, G(Z)) = 50 + 25 * ( \\
    \qquad Softsign(Logit(FakeLabel(G), \epsilon)) \\
    \qquad - Softsign(Logit(D(G(Z)), \epsilon)) \\
  )
\end{array}
$$

## Labels and Factors

The real and fake label values are in the open interval from 0 to 1.
Each label value is tunable.

The discriminator and generator use different label targets:
The discriminator target for real data is usually close to 1.
The discriminator target for fake data is usually close to 0.
The generator target for real data is usually close to 0.
The generator target for fake data is usually close to 1.

Each loss factor is a real number and is tunable.
The factors usually add up to 1.

## Helper Functions

$$
BCELoss(result, target) = - target * \log(result) - (1 - target) * \log(1 - result)
$$

$$
Softsign(value) = \frac{value}{1 + |value|}
$$

$$
Logit(value) = \log\left(\frac{value}{1 - value}\right)
$$

$$
\log(value) = \ln(value)
$$

# Predictive Training

The predictive training method follows the prediction technique in [2].
It adds a non-trivial prediction factor to the parameter prediction.

Let the parameters before the latest backpropagation in `D` be $\theta(D, Previous)$.
Let the parameters before the latest backpropagation in `G` be $\theta(G, Previous)$.
Let the current parameters in `D` be $\theta(D, Current)$.
Let the current parameters in `G` be $\theta(G, Current)$.
Let the predicted parameters in `D` be $\theta(D, Prediction)$.
Let the predicted parameters in `G` be $\theta(G, Prediction)$.

$$
\theta(D, Prediction) = \theta(D, Current)
  + PredictionFactor(D) * (\theta(D, Current) - \theta(D, Previous))
$$

$$
\theta(G, Prediction) = \theta(G, Current)
  + PredictionFactor(G) * (\theta(G, Current) - \theta(G, Previous))
$$

The predicted discriminator parameters serve as the optimization target of the generator in the next backpropagation.
The predicted generator parameters serve as the optimization target of the discriminator in the next backpropagation.

`PredictionFactor(D)` and `PredictionFactor(G)` are tunable real numbers.

# References

[1] I. J. Goodfellow et al. (Jun. 2014). Generative Adversarial Networks. arXiv [Online]. Available:
https://arxiv.org/abs/1406.2661

[2] A. Yadav, S. Shah, Z. Xu, D. Jacobs, and T. Goldstein. (Feb. 2018). Stabilizing Adversarial Nets With Prediction
Methods. arXiv [Online]. Available: https://arxiv.org/abs/1705.07364

[3] M. Arjovsky, S. Chintala, and L. Bottou. (Dec. 2017). Wasserstein GAN. arXiv [Online]. Available:
https://arxiv.org/abs/1701.07875

# DDPM Algorithms

# Denoising Diffusion Probabilistic Model

The model has a fixed forward noising process and a learned reverse denoising process.
The forward process and the simplified training objective follow [1].
The cosine noise schedule follows [2].

# Forward Process

Let `x_0` be a clean image scaled to the range from -1 to 1.
The forward process adds Gaussian noise according to the variance schedule `beta_1, ..., beta_T`.

$$
q(x_t \mid x_{t-1}) = \mathcal{N}\left(x_t; \sqrt{1 - \beta_t} x_{t-1}, \beta_t I\right)
$$

Let `alpha_t = 1 - beta_t` and `alpha_bar_t = product_{s=1}^{t} alpha_s`.
The forward process at an arbitrary timestep has the closed form:

$$
q(x_t \mid x_0) = \mathcal{N}\left(x_t; \sqrt{\bar{\alpha}_t} x_0, (1 - \bar{\alpha}_t) I\right)
$$

The implementation samples a noisy image with the reparameterization:

$$
x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t} \epsilon
$$

where `epsilon` is standard normal noise.

# Noise Schedules

The linear schedule uses beta values from `beta_start` to `beta_end`.
The default configuration uses the cosine schedule.

$$
f(t) = \cos\left(\frac{t / T + s}{1 + s} \cdot \frac{\pi}{2}\right)^2
$$

$$
\bar{\alpha}_t = \frac{f(t)}{f(0)}
$$

$$
\beta_t = 1 - \frac{\bar{\alpha}_t}{\bar{\alpha}_{t-1}}
$$

The cosine offset `s` defaults to 0.008.
The beta values are clamped to the range from 1e-8 to 0.999.

# Reverse Process

The learned reverse process predicts the Gaussian transition from a noisy image and a timestep.

$$
p_\theta(x_{t-1} \mid x_t) = \mathcal{N}\left(x_{t-1}; \mu_\theta(x_t, t), \Sigma_\theta(x_t, t)\right)
$$

The denoiser predicts the noise `epsilon_theta(x_t, t)` and the reverse mean follows [1]:

$$
\mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}}
\left(x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \epsilon_\theta(x_t, t)\right)
$$

The clean image estimate from a noisy image and predicted noise is:

$$
\hat{x}_0 = \frac{x_t - \sqrt{1 - \bar{\alpha}_t} \epsilon_\theta(x_t, t)}{\sqrt{\bar{\alpha}_t}}
$$

The reverse transition for an arbitrary previous timestep uses the posterior variance:

$$
\tilde{\beta}_t = \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t} \beta_t
$$

The previous state adds Gaussian noise with variance `tilde_beta_t` for every step except the final step.
The final step returns the clean image estimate without added noise.

# Training Objective

The training loop follows Algorithm 1 of [1].
For each clean image batch, the algorithm samples a uniform timestep for each image and standard normal noise.
It minimizes the simplified objective:

$$
L_{\text{simple}}(\theta) =
\mathbb{E}_{t, x_0, \epsilon} \left[ \left\| \epsilon - \epsilon_\theta(x_t, t) \right\|^2 \right]
$$

The validation loop uses fixed noise and fixed timestep indices for each validation batch.

# Reverse Sampling

The generation loop follows Algorithm 2 of [1].
It starts from a standard normal tensor `x_T`.
For each sampling timestep from the final index to the first index, the model predicts the noise and applies the
reverse transition.
The sampling configuration supports a reduced sampling timestep count with evenly spaced indices over the training
schedule.
The sampling indices include the first and the last training timesteps and contain no duplicate indices.

# References

[1] J. Ho, A. Jain, and P. Abbeel. (Jun. 2020). Denoising Diffusion Probabilistic Models. arXiv [Online].
Available: https://arxiv.org/abs/2006.11239

[2] A. Nichol and P. Dhariwal. (Feb. 2021). Improved Denoising Diffusion Probabilistic Models. arXiv [Online].
Available: https://arxiv.org/abs/2102.09672

[3] C. Luo. (Aug. 2022). Understanding Diffusion Models: A Unified Perspective. arXiv [Online].
Available: https://arxiv.org/abs/2208.11970

[4] L. Yang et al. (Sep. 2022). Diffusion Models: A Comprehensive Survey of Methods and Applications. arXiv [Online].
Available: https://arxiv.org/abs/2209.00796

# DiT Algorithms

# MDT Continuous-Time Diffusion Transformer

The model has a continuous-time diffusion training objective, Karras preconditioning, and a deterministic DDIM
sampler following Reuss et al. (2024).
The denoiser backbone follows the Multimodal Diffusion Transformer (MDT) encoder-decoder in Reuss et al. (2024).
The decoder uses the AdaLN-Zero block design from Peebles and Xie (2022).
The residual depth aggregation follows Full Attention Residuals in Kimi Team (2026).

# Continuous-Time Diffusion

The noise level `sigma` ranges from `sigma_min = 0.001` to `sigma_max = 80.0`.
The noisy sample is constructed with additive noise:

$$
x_{\sigma} = x_0 + \sigma \epsilon,\quad \epsilon \sim \mathcal{N}(0, I)
$$

The noise level for each sample is drawn from a truncated log-logistic distribution:

$$
\log \sigma \sim \text{Logistic}(\mu, s), \quad \sigma \in [\sigma_{\min}, \sigma_{\max}]
$$

The implementation samples the truncated logistic distribution through its inverse cumulative distribution
function.

# Karras Preconditioning

The model applies the Karras preconditioning functions from Reuss et al. (2024) and Karras et al. (2022):

$$
c_{\text{skip}}(\sigma) = \frac{\sigma_{\text{data}}^2}{\sigma_{\text{data}}^2 + \sigma^2}
$$

$$
c_{\text{out}}(\sigma) = \frac{\sigma \sigma_{\text{data}}}{\sqrt{\sigma_{\text{data}}^2 + \sigma^2}}
$$

$$
c_{\text{in}}(\sigma) = \frac{1}{\sqrt{\sigma_{\text{data}}^2 + \sigma^2}}
$$

$$
c_{\text{noise}}(\sigma) = \frac{1}{4} \ln \sigma
$$

The preconditioned denoiser output is:

$$
D_\theta(x; \sigma) = c_{\text{skip}}(\sigma) x +
c_{\text{out}}(\sigma) F_\theta\left(c_{\text{in}}(\sigma) x, c_{\text{noise}}(\sigma)\right)
$$

The network receives the scaled noisy image and the continuous sinusoidal embedding of `c_noise`.
The network returns the scaled clean image prediction, and the forward pass combines the skip and output paths.

# Training Objective

The training loop follows the score matching loss and noise weighting in Reuss et al. (2024):

$$
L_{\text{SM}}(\theta) = \mathbb{E}_{\sigma, x_0, \epsilon}
\left[ \alpha(\sigma) \left\| D_\theta(x_0 + \sigma \epsilon; \sigma) - x_0 \right\|_2^2 \right]
$$

The loss weight uses the inverse squared output preconditioning scale from Karras et al. (2022):

$$
\alpha(\sigma) = \frac{1}{c_{\text{out}}(\sigma)^2}
= \frac{\sigma^2 + \sigma_{\text{data}}^2}{\sigma^2 \sigma_{\text{data}}^2}
$$

The default optimizer is AdamW with learning rate `1e-4` and weight decay zero.
The validation loop uses fixed noise and fixed noise levels for each validation batch.

# MDT Encoder-Decoder Network

The denoiser patchifies an input image `(B, C, I, I)` into `T = (I / p)^2` tokens with hidden size `d`.
A fixed two-dimensional sine-cosine position embedding is added to the tokens.

The MDT encoder processes the observation tokens with self-attention blocks and Attention Residuals and produces
latent context tokens.
The MDT decoder denoises the token sequence with self-attention, cross-attention to the encoder memory tokens,
and a feed-forward network.

Each MDT decoder block applies AdaLN-Zero conditioning from the noise-level embedding.
A modulation linear layer produces nine vectors from the conditioning vector `c`:

$$
\left[\gamma_1, \beta_1, \alpha_1, \gamma_2, \beta_2, \alpha_2, \gamma_3, \beta_3, \alpha_3\right]
= \text{Linear}\left(\text{SiLU}(c)\right)
$$

The block applies the three groups of shift, scale, and gate values to self-attention, cross-attention, and the
feed-forward path.
The modulation linear layer starts at zero, so each decoder block starts as the identity map.
The final adaptive layer norm regresses a final scale and shift, and the final linear layer starts at zero.

# Attention Residuals

Let `sources` contain the token embedding `h_1` and all previous attention and feed-forward outputs.
For layer `l`, the module computes softmax attention over depth sources:

$$
\alpha_{i \to l} = \text{softmax}_i\left(w_l^\top \text{RMSNorm}(v_i)\right)
$$

$$
h_l = \sum_i \alpha_{i \to l} v_i
$$

Here `w_l` is a learned pseudo-query vector for the layer, and `v_i` are the source tensors.
If a source tensor has a different shape from the target token tensor, the module applies n-dimensional linear
interpolation to fit the source to the target shape before mixing.
The encoder, decoder sublayers, and final output path use Full Attention Residuals.

# Reverse Sampling

The generation loop uses the deterministic MDT DDIM sampler with an exponential sigma schedule from `sigma_max`
to `sigma_min` and ends at zero.
The schedule follows Reuss et al. (2024).
For each noise level `sigma_i` and next noise level `sigma_next`, the model predicts the clean image `D` and applies:

$$
x_{\text{next}} = D + \frac{\sigma_{\text{next}}}{\sigma_i} (x_i - D)
$$

When `sigma_next` is zero, the update returns the clean prediction `D`.
The default sampling configuration uses 10 steps, following Reuss et al. (2024).

# References

[1] M. Reuss, O. E. Yagmurlu, F. Wenzel, and R. Lioutikov. (Jul. 2024). Multimodal Diffusion Transformer:
Learning Versatile Behavior from Multimodal Goals. arXiv [Online]. Available: https://arxiv.org/abs/2407.05996

[2] W. Peebles and S. Xie. (Dec. 2022). Scalable Diffusion Models with Transformers. arXiv [Online].
Available: https://arxiv.org/abs/2212.09748

[3] Kimi Team. (Mar. 2026). Attention Residuals. arXiv [Online].
Available: https://arxiv.org/abs/2603.15031

[4] T. Karras, M. Aittala, T. Aila, and S. Laine. (Jun. 2022). Elucidating the Design Space of Diffusion-Based
Generative Models. arXiv [Online]. Available: https://arxiv.org/abs/2206.00364

# FM Algorithms

# Optimal-Transport Conditional Flow Matching

Flow matching trains a continuous normalizing flow by regressing a velocity field without simulating the ODE during
training (Lipman et al., 2022; Liu et al., 2022; Tong et al., 2023).
The implementation uses the linear interpolant between a standard normal noise sample `x_0` and a clean image `x_1`:

$$
x_t = (1 - t) x_0 + t x_1, \quad t \in [0, 1]
$$

The conditional target velocity is constant along the straight path:

$$
u_t(x_t \mid x_0, x_1) = x_1 - x_0
$$

The training objective is the mean squared velocity error:

$$
L_{CFM}(\theta) = \mathbb{E}_{t, x_0, x_1} \left\| v_\theta(x_t, t) - (x_1 - x_0) \right\|^2
$$

# Logit-Normal Time Sampling

The training time follows a shifted logit-normal distribution (Esser et al., 2024):

$$
\text{logit}(t) \sim \mathcal{N}(m, s^2), \qquad t' = \frac{r t}{1 + (r - 1) t}
$$

The default configuration uses `m = 0`, `s = 1`, and `r = 1` for 32 by 32 pixel data.
The shift `r` moves more training weight toward the data end for larger image resolutions.

# Velocity Prediction Network

The velocity network uses the MDT Diffusion Transformer encoder-decoder with AdaLN-Zero conditioning and Full
Attention Residuals in `aid_in.fm.libs.modelers`.
Each decoder block starts as the identity map because the modulation projections and output layer initialize to zero.
The forward pass receives the interpolant state and the continuous flow time and returns the predicted velocity.

# Sampling

Generation integrates the learned velocity from noise time zero to data time one with a deterministic ODE solver:

$$
x_{t + \Delta t} = x_t + \Delta t \, v_\theta(x_t, t)
$$

The implementation supports first-order Euler steps and second-order Heun steps.
It also supports a linear time grid and an ease-in-out time profile (Bondar and Babenko, 2026).

# Exponential Moving Average And Learning Rate Schedule

The flow matching modeler maintains an exponential moving average of the model weights for sampling and export.
The default configuration uses a cosine learning rate schedule with warmup and a minimum learning rate ratio.

# References

[1] Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, and M. Le. (Oct. 2022). Flow Matching for Generative Modeling.
arXiv [Online]. Available: https://arxiv.org/abs/2210.02747

[2] X. Liu, C. Gong, and Q. Liu. (Sep. 2022). Flow Straight and Fast: Learning to Generate and Transfer Data with
Rectified Flow. arXiv [Online]. Available: https://arxiv.org/abs/2209.03003

[3] A. Tong et al. (Feb. 2023). Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal
Transport. arXiv [Online]. Available: https://arxiv.org/abs/2302.00482

[4] P. Esser et al. (Mar. 2024). Scaling Rectified Flow Transformers for High-Resolution Image Synthesis. arXiv
[Online]. Available: https://arxiv.org/abs/2403.03206

[5] N. Ma et al. (Jan. 2024). SiT: Exploring Flow and Diffusion-based Generative Models with Scalable Interpolant
Transformers. arXiv [Online]. Available: https://arxiv.org/abs/2401.08740

[6] V. Bondar and V. Babenko. (Dec. 2026). Velocity-Profile Rescheduling of Pretrained Flow-Matching Image Generators
at Small Step Budgets. arXiv [Online]. Available: https://arxiv.org/abs/2612.24199
