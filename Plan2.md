# Neural Network–Based Decomposition of Inclusive Cross Section

## 1. Problem Formulation

We aim to construct a neural network:
\[
f_\theta: (E, \theta, \omega, \cos\theta, Q^2, \sigma_{DNN}) \rightarrow (x_{QE}, x_{MEC}, x_{SPP})
\]

such that:
\[
x_{QE} + x_{MEC} + x_{SPP} = 1,\quad x_i \ge 0
\]

and:
\[
\sigma_i = x_i \cdot \sigma_{DNN}
\]

The decomposition must:
- Respect NuWro QE(SF) behavior
- Deviate from Bosted–Christy where necessary
- Handle pathological regions where:
  \[
  \sigma_{QE}^{NuWro} > \sigma_{DNN}
  \]

---

## 2. Data Preparation

### 2.1 Inputs
For each kinematic point:
- \(E/20\)
- \(\theta\)
- \(\omega/20\)
- \(\cos\theta\)
- \(Q^2/100\)
- \(\sigma_{DNN}\)
- Optional: \(\log(\sigma_{DNN})\)

### 2.2 Targets (Weak Supervision)
- BC-derived fractions:
  \[
  \tilde{y} = (x_{QE}^{BC}, x_{MEC}^{BC}, x_{SPP}^{BC})
  \]

### 2.3 Auxiliary Physics Inputs
- \(\sigma_{QE}^{NuWro}\)
- QE peak location (estimated numerically)
- Ensemble uncertainty:
  \[
  \delta\sigma = \sqrt{\mathrm{Var}(\sigma_{DNN})}
  \]

---

## 3. Handling the QE Overshoot Problem

Define:
\[
R_{QE} = \frac{\sigma_{QE}^{NuWro}}{\sigma_{DNN}}
\]

### Regime classification:

1. **Physical regime**:
   \[
   R_{QE} \le 1
   \]

2. **Overshoot regime**:
   \[
   R_{QE} > 1
   \]

In overshoot:
- QE must saturate the inclusive cross section:
  \[
  x_{QE} \approx 1
  \]
- MEC and SPP must be suppressed:
  \[
  x_{MEC}, x_{SPP} \approx 0
  \]

---

## 4. Neural Network Architecture

### 4.1 Structure
- Fully connected MLP
- Depth: 5–6 layers
- Width: 128–256 neurons
- Activation: SiLU or GELU

### 4.2 Stabilization
- Layer normalization
- Residual connections

### 4.3 Output Layer
Softmax:
\[
(x_{QE}, x_{MEC}, x_{SPP}) = \mathrm{softmax}(z)
\]

---

## 5. Training Strategy

### Phase 1: Pretraining (BC imitation)

\[
\mathcal{L}_{BC} = \|x - \tilde{y}\|^2
\]

---

### Phase 2: Physics-Constrained Training

\[
\mathcal{L} = w(x)\cdot(\mathcal{L}_{QE} + \lambda_{BC}\mathcal{L}_{BC}) + \mathcal{L}_{overshoot} + \mathcal{L}_{smooth}
\]

---

## 6. Loss Components

### 6.1 QE Consistency Loss

**Case 1: \(R_{QE} \le 1\)**

\[
\mathcal{L}_{QE} =
\left(x_{QE} \cdot \sigma_{DNN} - \sigma_{QE}^{NuWro}\right)^2
\]

**Case 2: \(R_{QE} > 1\)**

\[
\mathcal{L}_{QE} =
(x_{QE} - 1)^2
\]

---

### 6.2 Overshoot Regularization

\[
\mathcal{L}_{overshoot} =
\mathbf{1}_{R_{QE}>1} \cdot \left(x_{MEC}^2 + x_{SPP}^2\right)
\]

---

### 6.3 Conditional MEC Suppression

\[
\mathcal{L}_{MEC} =
\mathbf{1}_{(R_{QE}>1)\ \cap\ (\omega < \omega_{peak})} \cdot x_{MEC}^2
\]

---

### 6.4 Smoothness Regularization

\[
\mathcal{L}_{smooth} = \|\nabla_x f_\theta(x)\|^2
\]

---

### 6.5 Uncertainty Weighting

\[
w(x) = \frac{1}{\delta\sigma^2 + \epsilon}
\]

---

## 7. Alternative Parameterization (Recommended)

Predict:
\[
r_{QE} = \frac{\sigma_{QE}}{\sigma_{QE}^{NuWro}}
\]

Then:
\[
\sigma_{QE}^{pred} = r_{QE} \cdot \sigma_{QE}^{NuWro}
\]

\[
x_{QE} = \frac{\sigma_{QE}^{pred}}{\sigma_{DNN}}
\]

---

## 8. Numerical QE Peak Detection

- Use central finite differences
- Apply smoothing (Savitzky–Golay)
- Identify zero-crossing of derivative

---

## 9. Iterative Refinement Loop

1. Train network  
2. Compute \(\sigma_{QE}^{pred}\)  
3. Compare with NuWro QE  
4. Reweight high-error regions  
5. Retrain  

---

## 10. Validation Metrics

- QE agreement ratio  
- Fraction bounds  
- Smoothness  
- MEC physical behavior  

---

## 11. Practical Considerations

- Replace hard indicators with sigmoids  
- Normalize inputs  
- Early stopping based on QE loss  
- Track overshoot regions separately  

---

## 12. Conceptual Summary

Decomposition is treated as a constrained latent-variable problem:
- BC → initialization  
- NuWro QE → anchor  
- Overshoot → constraint  
- MEC → residual  

---

## 13. Bayesian Extension (Uncertainty-Aware Decomposition)

### 13.1 Motivation

The current formulation produces **point estimates**:
\[
(x_{QE}, x_{MEC}, x_{SPP})
\]

However:
- The input cross section has uncertainty (ensemble variance)
- The decomposition is not unique
- Physics constraints introduce structured ambiguity

Thus, we instead model:
\[
(x_{QE}, x_{MEC}, x_{SPP}) \sim p_\theta(x \mid \text{inputs})
\]

---

### 13.2 Dirichlet Output Distribution

Use a **Dirichlet distribution**:
\[
p(x_{QE}, x_{MEC}, x_{SPP}) = \mathrm{Dir}(\alpha_{QE}, \alpha_{MEC}, \alpha_{SPP})
\]

Network outputs:
\[
\alpha_i = \mathrm{softplus}(z_i) + 1
\]

Properties:
- Enforces positivity
- Enforces sum-to-one
- Encodes uncertainty via concentration:
  - Large \(\sum \alpha_i\) → confident
  - Small \(\sum \alpha_i\) → uncertain

---

### 13.3 Expected Fractions

\[
\mathbb{E}[x_i] = \frac{\alpha_i}{\sum_j \alpha_j}
\]

Use expectation for:
\[
\sigma_i^{pred} = \mathbb{E}[x_i] \cdot \sigma_{DNN}
\]

---

### 13.4 Bayesian Loss Formulation

#### (1) QE Likelihood

\[
\mathcal{L}_{QE} =
\frac{\left(\mathbb{E}[x_{QE}] \cdot \sigma_{DNN} - \sigma_{QE}^{NuWro}\right)^2}{\delta\sigma^2}
\]

---

#### (2) BC Prior as KL Divergence

Define:
\[
\tilde{\alpha}_i = c \cdot \tilde{y}_i
\]

Then:
\[
\mathcal{L}_{BC} = \mathrm{KL}\left(\mathrm{Dir}(\tilde{\alpha}) \,\|\, \mathrm{Dir}(\alpha)\right)
\]

---

#### (3) Overshoot Constraint

\[
\mathcal{L}_{overshoot} =
\mathbf{1}_{R_{QE}>1} \cdot
\left(
(\mathbb{E}[x_{QE}] - 1)^2 + \mathbb{E}[x_{MEC}]^2 + \mathbb{E}[x_{SPP}]^2
\right)
\]

---

#### (4) Entropy Regularization

Encourage uncertainty where appropriate:

\[
\mathcal{L}_{entropy} = - \lambda_H \cdot H(\mathrm{Dir}(\alpha))
\]

This prevents overconfident incorrect decompositions.

---

### 13.5 Incorporating DNN Ensemble Uncertainty

Instead of only weighting loss:

Model:
\[
\sigma_{DNN} \sim \mathcal{N}(\mu, \delta\sigma^2)
\]

Propagate into QE term:

\[
\mathcal{L}_{QE} =
\mathbb{E}_{\sigma \sim \mathcal{N}} \left[
(\mathbb{E}[x_{QE}] \cdot \sigma - \sigma_{QE}^{NuWro})^2
\right]
\]

Approximation:

\[
\approx
(\mathbb{E}[x_{QE}] \cdot \mu - \sigma_{QE}^{NuWro})^2
+ (\mathbb{E}[x_{QE}])^2 \cdot \delta\sigma^2
\]

---

### 13.6 Practical Interpretation

- Output now encodes **both decomposition and confidence**
- High uncertainty regions (e.g., overlapping QE/SPP) naturally produce broad distributions
- Overshoot regions produce sharply peaked Dirichlet (QE ≈ 1)

---

### 13.7 Advantages

- Resolves non-uniqueness of decomposition  
- Integrates ensemble uncertainty at model level  
- Produces uncertainty-aware physics predictions  
- More stable under extrapolation  

---

## 14. Final Conceptual View

The full system becomes:

- Deterministic DNN → inclusive cross section  
- Bayesian decomposition network → probabilistic channel fractions  
- Physics constraints → structured priors  
- NuWro QE → anchoring likelihood  

This effectively defines a **physics-informed probabilistic latent decomposition model**.

---
