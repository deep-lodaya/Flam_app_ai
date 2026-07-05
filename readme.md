# Methodology, Optimization, and Verification Report

This repository contains an optimized, mathematically grounded solution to extract unknown parametric curve parameters ($\theta$, $M$, $X$) from an empirical dataset (`xy_data.csv`). By utilizing affine geometry and an analytical coordinate projection matrix, this approach eliminates row-ordering dependencies and avoids expensive spatial distance searches, achieving near-instantaneous, deterministic convergence.

---

## 1. Core Mathematical Framework & Transformation

The assignment specifies a parametric curve generated over a continuous temporal domain $6 \le t \le 60$:

$$x = t \cdot \cos\theta - e^{M|t|} \sin(0.3t) \sin\theta + X$$
$$y = 42 + t \cdot \sin\theta + e^{M|t|} \sin(0.3t) \cos\theta$$

Rather than treating these equations as decoupled, black-box coordinate generators, we isolate the invariant translation components and collect terms. By introducing the high-frequency oscillatory envelope function $f(t) = e^{M|t|} \sin(0.3t)$, the system can be rewritten explicitly as an affine transformation combining a **2D translation vector** and a **2D rotation matrix**:

$$\begin{pmatrix} x - X \\ y - 42 \end{pmatrix} = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix} \begin{pmatrix} t \\ f(t) \end{pmatrix}$$

This matrix decomposition reveals that the empirical data describes a structured geometric trajectory structured by a deterministic timeline $t$, rotated rigidly by an angle $\theta$, and offset from the origin by an absolute translation of $(X, 42)$.

---

## 2. Solving for $t$ via Rotation-Invariant Projection

In standard optimization loops, a distance metric tensor (`scipy.spatial.distance.cdist`) is commonly deployed to match target coordinates to their nearest spatial neighbors on a densely sampled synthetic grid. This method is computationally expensive ($\mathcal{O}(N \times M)$) per iteration. Alternatively, assuming strict sequential row ordering can fail if the underlying data points are shuffled or permuted.

To create a lean, order-invariant algorithm, we isolate $t$ analytically. Because the matrix multiplying our target vector is an orthogonal rotation matrix, its inverse is simply its transpose. Multiplying both sides by the inverse rotation matrix yields:

$$\begin{pmatrix} t_{\text{derived}} \\ f(t)_{\text{derived}} \end{pmatrix} = \begin{pmatrix} \cos\theta & \sin\theta \\ -\sin\theta & \cos\theta \end{pmatrix} \begin{pmatrix} x - X \\ y - 42 \end{pmatrix}$$

Extracting the first linear system equation gives us the exact value of $t$ for any coordinate pair directly, independent of row index or permutation:

$$t_{\text{derived}} = (x - X)\cos\theta + (y - 42)\sin\theta$$

By using this algebraic projection, we calculate the exact theoretical timeline marker for every empirical point instantly, bounding the derived array to the strict domain parameters ($6 \le t \le 60$). The problem is effectively reduced from a blind spatial grid search to a direct **point-to-point algebraic residual minimization**.

---

## 3. Loss Optimization Landscape

For any given state configuration vector $\mathbf{p} = [\theta, M, X]^T$:
1. The true operational timelines $\mathbf{t}_{\text{derived}}$ are recovered directly from the empirical targets.
2. The recovered timeline is pushed back through the parametric formulas to generate ideal coordinates ($x_{\text{pred}}, y_{\text{pred}}$).
3. The absolute pointwise deviations are computed and aggregated via an element-wise mean reduction ($L_1$ norm).

Because the analytical projection maps out a smooth, continuous error surface, stochastic global optimization heuristics (such as Genetic Algorithms or Differential Evolution) are no longer required. Instead, we implement the **L-BFGS-B (Limited-memory Broyden–Fletcher–Goldfarb–Shanno with Box constraints)** algorithm. This quasi-Newton method computes local gradient approximations to rapidly skate down the smooth error surface, converging on the absolute global minimum in milliseconds while respecting the assignment boundary constraints:

* $0^{\circ} < \theta < 50^{\circ}$
* $-0.05 < M < 0.05$
* $0 < X < 100$
