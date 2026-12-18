# AIDesign-GAN Algorithms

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
