"""
MMU GS#5 — 1D Linear Coupled Field (w2, w3, w4) with Prestress on w3, w4

Script classification
  Canonical Simulation: linear M–C–K(a) field on a 1D nearest-neighbor lattice (3 DOF per site)

Canon notes
  - We simulate the internal field only: w = (w2, w3, w4). No projection to w1 is performed here.
  - Prestress is a static background (operating point):
      w2_0 = 0      (vacuum electric prestress is zero, canonical)
      w3_0 != 0     (optional torsional bias / arrow-of-time context)
      w4_0 != 0     (vacuum volumetric prestress / groundstate)
  - Geometry enters only through a vacuum scale a_vak and the canonical stiffness scaling:
      a_vak = a0 + gamma_a * w4_0
      K(a)  = K0 / a^3
  - Excitation is introduced exclusively via an explicit external force F(t) applied at the
    left boundary (cell 0). No hidden rescaling or implicit driving is allowed.

Numerics
  - Time integration: Velocity-Verlet (explicit, fixed dt)
  - Mandatory diagnostics: symmetry, positive definiteness of M and K
"""

import numpy as np


# ----------------------------- helpers (thin core) -----------------------------
def is_pos_def(A: np.ndarray) -> bool:
    """Return True if A is positive definite (Cholesky test)."""
    try:
        np.linalg.cholesky(A)
        return True
    except np.linalg.LinAlgError:
        return False


def build_global_matrices(
    N: int,
    m_diag=(1.0, 1.0, 1.0),
    # base (unscaled) on-site stiffness (includes cross-couplings)
    k2=1.0, k3=1.2, k4=1.3, k23=0.0, k24=0.02, k34=0.03,
    # nearest-neighbor coupling (per-axis; off-diag NN couplings are zero by default)
    k_nn2=0.08, k_nn3=0.08, k_nn4=0.08,
    # geometry / prestress (vacuum)
    a0=1.0, gamma_a=0.02, w4_0=0.5,
):
    """
    Build global mass matrix M and stiffness matrix K for a 1D chain of N sites with
    3 internal DOF per site: (w2,w3,w4).

    Geometry:
      a_vak = a0 + gamma_a*w4_0
      Kcell = Kcell0 / a_vak^3
      Knn   = Knn0   / a_vak^3
    """
    dof = 3 * N

    # vacuum geometry from volumetric prestress
    a_vak = a0 + gamma_a * w4_0
    if a_vak <= 0.0:
        raise ValueError("a_vak must be > 0 (check gamma_a and w4_0).")

    # canonical stiffness scaling
    scale = 1.0 / (a_vak ** 3)

    # on-site stiffness (3x3) with cross-couplings
    Kcell = np.array(
        [[k2,  k23, k24],
         [k23, k3,  k34],
         [k24, k34, k4]],
        dtype=float,
    ) * scale

    # nearest-neighbor coupling stiffness (3x3), diagonal by default
    Knn = np.diag([k_nn2, k_nn3, k_nn4]).astype(float) * scale

    M = np.zeros((dof, dof), dtype=float)
    K = np.zeros((dof, dof), dtype=float)

    # diagonal mass (same for each cell)
    m2, m3, m4 = m_diag

    for n in range(N):
        idx = slice(3 * n, 3 * n + 3)

        # mass block
        M[idx, idx] = np.diag([m2, m3, m4])

        # on-site stiffness block
        K[idx, idx] += Kcell

        # discrete Laplacian contribution (degree * Knn on diagonal)
        if n > 0:
            K[idx, idx] += Knn
        if n < N - 1:
            K[idx, idx] += Knn

        # neighbor couplings
        if n > 0:
            idxL = slice(3 * (n - 1), 3 * (n - 1) + 3)
            K[idx, idxL] += -Knn
        if n < N - 1:
            idxR = slice(3 * (n + 1), 3 * (n + 1) + 3)
            K[idx, idxR] += -Knn

    return M, K, a_vak


def vv_step(Minv, C, K, w, v, F, dt):
    """
    One explicit Velocity-Verlet step for:
      M wdd + C wd + K w = F
    Damping is treated explicitly (small dt regime).
    """
    a0 = Minv @ (F - C @ v - K @ w)
    w1 = w + v * dt + 0.5 * a0 * (dt * dt)
    a1 = Minv @ (F - C @ v - K @ w1)
    v1 = v + 0.5 * (a0 + a1) * dt
    return w1, v1


# ----------------------------- simulation config -----------------------------
N = 64
dt = 0.02
T = 800.0
steps = int(T / dt)

# prestress background (static operating point)
w2_0 = 0.0  # canonical: no vacuum electric prestress
w3_0 = 0.2  # optional torsional prestress (bias)
w4_0 = 0.5  # volumetric prestress (vacuum groundstate)

# geometry coupling (Simulation Canon minimal form)
a0 = 1.0
gamma_a = 0.02

# IMPORTANT: set couplings here (single source of truth)
K_PARAMS = dict(
    k2=1.0, k3=1.3, k4=1.31,
    k23=0.0, k24=0.02, k34=0.03,   # <--- set k24 here
    k_nn2=0.08, k_nn3=0.08, k_nn4=0.08,
)

# build matrices
M, K, a_vak = build_global_matrices(
    N,
    m_diag=(1.0, 1.0, 1.0),
    a0=a0, gamma_a=gamma_a, w4_0=w4_0,
    **K_PARAMS,
)

# damping: small uniform + optional boundary sponge
C = np.eye(3 * N) * 0.002

# optional sponge near boundaries (helps suppress reflections)
for n in range(N):
    s_left = max(0.0, (10 - n) / 10.0) ** 2
    s_right = max(0.0, (n - (N - 10)) / 10.0) ** 2
    s = s_left + s_right
    if s > 0.0:
        C[3 * n:3 * n + 3, 3 * n:3 * n + 3] += np.eye(3) * (0.02 * s)

# diagnostics: symmetry and positive definiteness
assert np.allclose(K, K.T, atol=1e-12), "K must be symmetric."
assert np.allclose(M, M.T, atol=1e-12), "M must be symmetric."
assert is_pos_def(M), "M must be positive definite."
assert is_pos_def(K), "K must be positive definite (stability fail)."

Minv = np.linalg.inv(M)

# state variables are DELTAS around prestress background:
# delta_w = (w2-w2_0, w3-w3_0, w4-w4_0). Background itself is not integrated.
w = np.zeros(3 * N, dtype=float)
v = np.zeros(3 * N, dtype=float)

# drive at left boundary (cell 0): vector drive, default excite w2 channel
drive_amp = 0.02
drive_fHz = 0.06
drive_w = 2.0 * np.pi * drive_fHz


def force_vec(t: float) -> np.ndarray:
    """External force applied at cell 0 in (w2,w3,w4)."""
    F = np.zeros(3 * N, dtype=float)
    f2 = drive_amp * np.sin(drive_w * t)
    f3 = 0.0
    f4 = 0.0
    F[0:3] = np.array([f2, f3, f4], dtype=float)
    return F


# storage: right-end readout and mechanical energy
out = np.zeros((steps, 3), dtype=float)
E = np.zeros(steps, dtype=float)

# (optional) quick sanity print: on-site coupling at cell 0
print("On-site K block (cell 0):\n", K[0:3, 0:3])
print("On-site coupling K[0,2] (w2-w4):", K[0, 2])

# ----------------------------- time loop -----------------------------
for i in range(steps):
    t = i * dt
    F = force_vec(t)

    w, v = vv_step(Minv, C, K, w, v, F, dt)

    # read out at right boundary (cell N-1)
    out[i, :] = w[3 * (N - 1):3 * (N - 1) + 3]

    # mechanical energy (not conserved with drive + damping)
    E[i] = 0.5 * (v @ (M @ v)) + 0.5 * (w @ (K @ w))

# ----------------------------- results (prints) -----------------------------
print("\n=== MMU GS#5 — 1D Coupled Field (Linear) ===")
print(f"N={N}  dt={dt}  T={T}  steps={steps}")
print(f"Prestress: w2_0={w2_0}  w3_0={w3_0}  w4_0={w4_0}")
print(f"Geometry: a_vak = a0 + gamma_a*w4_0 = {a_vak:.6f}  (a0={a0}, gamma_a={gamma_a})")
print(f"Stability: K positive definite = {is_pos_def(K)}")
print(f"Drive: amp={drive_amp}  fHz={drive_fHz}  applied at cell 0 on (w2,w3,w4)=(f2,0,0)")

rms_window = slice(int(0.7 * steps), steps)
rms_out = np.sqrt(np.mean(out[rms_window, :] ** 2, axis=0))
print("Right-end RMS response (w2,w3,w4):", rms_out)
print("Energy stats (min,max):", float(E.min()), float(E.max()))

# Optional plotting (kept off by default)
# import matplotlib.pyplot as plt
# t = np.arange(steps) * dt
# plt.figure(); plt.plot(t, out[:, 0]); plt.title("Right-end w2(t)"); plt.xlabel("t"); plt.ylabel("w2"); plt.show()
# plt.figure(); plt.plot(t, out[:, 1]); plt.title("Right-end w3(t)"); plt.xlabel("t"); plt.ylabel("w3"); plt.show()
# plt.figure(); plt.plot(t, out[:, 2]); plt.title("Right-end w4(t)"); plt.xlabel("t"); plt.ylabel("w4"); plt.show()
# plt.figure(); plt.plot(t, E); plt.title("Mechanical Energy E(t)"); plt.xlabel("t"); plt.ylabel("E"); plt.show()
