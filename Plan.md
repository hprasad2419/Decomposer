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

This replaces your earlier hard MEC ≈ 0 condition with a **data-driven conditional constraint**.

---

## 4. Neural Network Architecture

### 4.1 Structure
- Fully connected MLP
- Depth: 5–6 layers
- Width: 128–256 neurons
- Activation: SiLU or GELU

### 4.2 Stabilization
- Layer normalization
- Residual connections (skip connections every 2 layers)

### 4.3 Output Layer
Softmax:
\[
(x_{QE}, x_{MEC}, x_{SPP}) = \mathrm{softmax}(z)
\]

---

## 5. Training Strategy

## Phase 1: Pretraining (BC imitation)

Loss:
\[
\mathcal{L}_{BC} = \|x - \tilde{y}\|^2
\]

Purpose:
- Initialize network in physically meaningful region

---

## Phase 2: Physics-Constrained Training

Total loss:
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

---

**Case 2: \(R_{QE} > 1\)**

QE is saturated:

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

Define QE-peak region using numerical derivative of \(\sigma_{QE}^{NuWro}\).

Apply:
\[
\mathcal{L}_{MEC} =
\mathbf{1}_{(R_{QE}>1)\ \cap\ (\omega < \omega_{peak})} \cdot x_{MEC}^2
\]

This encodes your refined statement:
- MEC ≈ 0 **only when QE overshoots and before QE peak**

---

### 6.4 Smoothness Regularization

\[
\mathcal{L}_{smooth} = \|\nabla_x f_\theta(x)\|^2
\]

Computed via finite differences.

---

### 6.5 Uncertainty Weighting

\[
w(x) = \frac{1}{\delta\sigma^2 + \epsilon}
\]

---

## 7. Alternative Parameterization (Recommended Upgrade)

Instead of predicting fractions directly:

### Predict:
\[
r_{QE} = \frac{\sigma_{QE}}{\sigma_{QE}^{NuWro}}
\]

Then:
\[
\sigma_{QE}^{pred} = r_{QE} \cdot \sigma_{QE}^{NuWro}
\]

and:
\[
x_{QE} = \frac{\sigma_{QE}^{pred}}{\sigma_{DNN}}
\]

Advantages:
- Enforces correct QE shape
- Stabilizes training in overshoot regions

---

## 8. Numerical QE Peak Detection

Since DNN is not differentiable:

1. Use finite differences:
   \[
   \frac{d\sigma}{d\omega} \approx \frac{\sigma(\omega+\Delta)-\sigma(\omega-\Delta)}{2\Delta}
   \]

2. QE peak:
   - Zero crossing of derivative
   - Confirm local maximum

3. Smooth derivative using Savitzky–Golay filter

---

## 9. Iterative Refinement Loop

1. Train network
2. Compute:
   \[
   \sigma_{QE}^{pred}
   \]
3. Compare to NuWro QE
4. Increase weights where mismatch is large
5. Retrain

Repeat until convergence.

---

## 10. Validation Metrics

Evaluate:

1. QE agreement:
\[
\frac{\sigma_{QE}^{pred}}{\sigma_{QE}^{NuWro}}
\]

2. Physicality:
- \(x_i \in [0,1]\)
- Smoothness across kinematics

3. Stability:
- Variation under DNN uncertainty

4. MEC behavior:
- Non-negative
- Appears only where QE insufficient

---

## 11. Practical Considerations

- Smooth all hard conditions using sigmoids:
  \[
  \mathbf{1}_{R_{QE}>1} \rightarrow \sigma(\alpha(R_{QE}-1))
  \]
- Normalize all inputs
- Use early stopping on QE loss
- Monitor overshoot regions separately

---

## 12. Conceptual Summary

This framework treats decomposition as a **constrained latent variable problem**:

- BC provides initialization (not truth)
- NuWro QE provides hard physics anchor
- Overshoot defines physically admissible region
- MEC emerges as residual where QE fails

The key structural improvement is:
> Replacing global assumptions (MEC ≈ 0 before peak) with **conditional constraints driven by QE–inclusive inconsistency**

---
