"""
MMU GS#11 — FIELD EQUATION TIME-INTEGRATION + ENERGY AUDIT + FFT MODE CHECK + BLOCH k-PACKET TEST
(ring lattice, periodic BC) — GOLD STANDARD (patched)

Key GS#11 upgrades vs your draft
1) **Energy-conserving integrator (undamped)**:
   - Uses *Velocity Verlet / Stormer–Verlet* (symplectic) when D=0,f=0  -> energy drift drops a lot.
2) **Damping-capable integrator**:
   - Uses Newmark-β (average acceleration, β=1/4, γ=1/2) for Rayleigh damping cases (stable).
3) **Gold FFT estimation**:
   - Uses window + parabolic peak interpolation (3-point) -> much sharper omega estimate.
4) **Gold mode measurement**:
   - For eigenmode test, measures generalized coordinate q(t) = u_mode^T M u(t)
     instead of a single DOF probe (removes leakage / mixing bias).
5) **Gold Bloch packet**:
   - Provides (A) simple axis packet and (B) optional *mode-targeted packet*
     using symbolic eigenvector at k0 (reduces wrong-branch excitation).

Deterministic, audit heavy, no plotting.
"""

from __future__ import annotations
import numpy as np


# ----------------------------- helpers -----------------------------
def sym(A: np.ndarray) -> np.ndarray:
    return 0.5 * (A + A.T)


def is_pos_def(A: np.ndarray) -> bool:
    try:
        np.linalg.cholesky(sym(A))
        return True
    except np.linalg.LinAlgError:
        return False


def is_pos_semidef(A: np.ndarray, tol: float = 1e-12) -> bool:
    w = np.linalg.eigvalsh(sym(A))
    return bool(np.min(w) >= -tol)


def generalized_eigh(K: np.ndarray, M: np.ndarray):
    """
    Solve K u = λ M u with K,M symmetric and M positive definite.
    Uses symmetric transform: A = M^{-1/2} K M^{-1/2}.
    Returns: lam (asc), U (physical eigenvectors), omega=sqrt(lam), G=U^T M U.
    """
    M = sym(M)
    K = sym(K)
    L = np.linalg.cholesky(M)          # M = L L^T
    Linv = np.linalg.inv(L)
    A = Linv @ K @ Linv.T              # A = M^{-1/2} K M^{-1/2}
    A = sym(A)

    lam, Y = np.linalg.eigh(A)
    lam = np.maximum(lam, 0.0)
    omega = np.sqrt(lam)

    U = Linv.T @ Y
    G = U.T @ M @ U
    return lam, U, omega, G


def rel_eig_residual(K: np.ndarray, M: np.ndarray, lam: float, u: np.ndarray) -> float:
    Ku = K @ u
    Mu = M @ u
    r = Ku - lam * Mu
    num = np.linalg.norm(r)
    den = np.linalg.norm(Ku) + np.linalg.norm(lam * Mu) + 1e-30
    return float(num / den)


def rayleigh_damping_matrix(M: np.ndarray, K: np.ndarray, alpha_M: float, alpha_K: float) -> np.ndarray:
    return sym(alpha_M * M + alpha_K * K)


def kinetic_energy(M: np.ndarray, v: np.ndarray) -> float:
    return float(0.5 * v.T @ (M @ v))


def potential_energy(K: np.ndarray, u: np.ndarray) -> float:
    return float(0.5 * u.T @ (K @ u))


def total_energy(M: np.ndarray, K: np.ndarray, u: np.ndarray, v: np.ndarray) -> float:
    return kinetic_energy(M, v) + potential_energy(K, u)


def stable_dt_from_omegamax(omega_max: float, steps_per_period: float = 80.0) -> float:
    """
    Deterministic time step from highest frequency.
    dt = (2π/ω_max) / steps_per_period
    """
    if omega_max <= 0:
        raise ValueError("omega_max must be > 0.")
    return float((2.0 * np.pi / omega_max) / steps_per_period)


# ----------------------------- model build -----------------------------
def build_global_matrices_ring(
    N: int,
    m_diag=(1.0, 1.0, 1.0),

    # on-site stiffness (unscaled) including mixing
    k2=1.0, k3=1.3, k4=1.31,
    k23=0.0, k24=0.02, k34=0.20,

    # NN stiffness (unscaled) INCLUDING optional NN mixing
    k_nn2=0.08, k_nn3=0.08, k_nn4=0.08,
    k_nn23=0.00, k_nn24=0.00, k_nn34=0.02,

    # geometry / prestress scaling
    a0=1.0, gamma_a=0.02, w4_0=0.5,

    # acoustic option
    acoustic_limit: bool = False,
):
    """
    1D ring, N sites, 3 DOF/site (w2,w3,w4).

    K = (Kcell0 + Laplacian(Knn0)) * scale,  scale = 1/a_vak^3,  a_vak=a0+gamma_a*w4_0

    - If acoustic_limit=True: Kcell0 -> 0 (pure Laplacian), K is semidefinite and ω(k=0)=0 modes exist.
    - Knn0 is FULL 3×3 symmetric (diagonal + optional off-diagonal mixing).
    """
    dof = 3 * N
    a_vak = a0 + gamma_a * w4_0
    if a_vak <= 0.0:
        raise ValueError("a_vak must be > 0 (check gamma_a, w4_0).")
    scale = 1.0 / (a_vak ** 3)

    Kcell0 = np.array(
        [[k2,  k23, k24],
         [k23, k3,  k34],
         [k24, k34, k4]], dtype=float
    )
    Kcell0 = sym(Kcell0)
    if acoustic_limit:
        Kcell0 = np.zeros((3, 3), dtype=float)

    Knn0 = np.array(
        [[k_nn2,   k_nn23, k_nn24],
         [k_nn23,  k_nn3,  k_nn34],
         [k_nn24,  k_nn34, k_nn4]], dtype=float
    )
    Knn0 = sym(Knn0)

    Kcell = Kcell0 * scale
    Knn  = Knn0  * scale

    M = np.zeros((dof, dof), dtype=float)
    K = np.zeros((dof, dof), dtype=float)

    m2, m3, m4 = m_diag
    for n in range(N):
        idx = slice(3*n, 3*n+3)
        M[idx, idx] = np.diag([m2, m3, m4])

        # on-site + Laplacian diagonal
        K[idx, idx] += Kcell + 2.0 * Knn

        # neighbors (periodic)
        nL = (n - 1) % N
        nR = (n + 1) % N
        idxL = slice(3*nL, 3*nL+3)
        idxR = slice(3*nR, 3*nR+3)
        K[idx, idxL] += -Knn
        K[idx, idxR] += -Knn

    return sym(M), sym(K), a_vak, scale, Kcell0, Knn0


# ----------------------------- symbolic operator -----------------------------
def symbol_dynamical_matrix(k: float, Kcell0: np.ndarray, Knn0: np.ndarray, scale: float) -> np.ndarray:
    """
    3×3 symbolic stiffness in k-space for NN Laplacian with FULL 3×3 Knn0:
      D(k) = (Kcell0 + 2(1-cos k) * Knn0) * scale
    """
    fac = 2.0 * (1.0 - np.cos(k))
    D0 = Kcell0 + fac * Knn0
    return sym(D0 * scale)


def symbol_generalized_eigs(k: float, Kcell0: np.ndarray, Knn0: np.ndarray, scale: float, m_diag=(1, 1, 1)):
    """
    Solve D(k) v = ω^2 M0 v, where M0=diag(m2,m3,m4).
    Returns ω (ascending) and V (columns are eigenvectors in component space).
    """
    M0 = np.diag(m_diag).astype(float)
    Dk = symbol_dynamical_matrix(k, Kcell0, Knn0, scale)
    lam, V, omg, _G = generalized_eigh(Dk, M0)
    return omg, V


# ----------------------------- deterministic reports / audits -----------------------------
def print_matrix_sanity(tag: str, N, a_vak, a0, gamma_a, w4_0, scale, Kcell0, Knn0, K):
    print(f"=== {tag} — MATRIX SANITY ===")
    print(f"N={N}  a_vak={a_vak:.6f}  (a0={a0}, gamma_a={gamma_a}, w4_0={w4_0})")
    print(f"scale = 1/a_vak^3 = {scale:.9f}")
    print("Unscaled on-site Kcell0:\n", Kcell0)
    print("Unscaled NN Knn0:\n", Knn0)
    print("Scaled on-site K block (site 0):\n", K[0:3, 0:3])
    print(
        "Scaled couplings (site0):",
        f"K[0,1]={float(K[0,1]):.6g}",
        f"K[0,2]={float(K[0,2]):.6g}",
        f"K[1,2]={float(K[1,2]):.6g}",
    )
    print()


def eigen_checks(tag: str, K, M, lam, U, G, n_check=12, acoustic_limit=False, tol_null=1e-12):
    print(f"=== {tag} — EIGEN CHECKS ===")
    I = np.eye(G.shape[0])
    GI = G - I
    print("M-orthonormality (U^T M U ≈ I):")
    print(f"  max|G-I| = {np.max(np.abs(GI)):.3e}   fro||G-I|| = {np.linalg.norm(GI):.3e}")

    idx = np.argsort(lam)[:n_check]
    if acoustic_limit:
        print("Eigen residuals (lowest by λ): idx : λ : residual")
        for i in idx:
            lam_i = float(lam[i])
            u = U[:, int(i)]
            if lam_i <= tol_null:
                abs_res = float(np.linalg.norm(K @ u - lam_i * (M @ u)))
                print(f"  {int(i):4d} : {lam_i:.3e} : abs_res={abs_res:.3e}  [NULLMODE_OK]")
            else:
                r = rel_eig_residual(K, M, lam_i, u)
                print(f"  {int(i):4d} : {lam_i:.6e} : rel_res={r:.3e}")
    else:
        print(f"Eigen residuals (lowest {len(idx)} by λ): idx : rel_residual")
        for i in idx:
            r = rel_eig_residual(K, M, float(lam[i]), U[:, int(i)])
            print(f"  {int(i):4d} : {r:.3e}")
    print()


# ----------------------------- integrators -----------------------------
def integrate_verlet_undamped(
    M: np.ndarray, K: np.ndarray,
    u0: np.ndarray, v0: np.ndarray,
    dt: float, n_steps: int,
):
    """
    Symplectic Velocity-Verlet for undamped/unforced:
        M ü + K u = 0
    Energy behaviour is far superior vs naive central difference for this case.

    Returns U_hist, V_hist, t_hist
    """
    dof = M.shape[0]
    Minv = np.linalg.inv(M)

    u = u0.copy()
    v = v0.copy()

    # a0
    a = -Minv @ (K @ u)

    U_hist = np.zeros((n_steps + 1, dof), dtype=float)
    V_hist = np.zeros((n_steps + 1, dof), dtype=float)
    t_hist = np.zeros(n_steps + 1, dtype=float)
    U_hist[0] = u
    V_hist[0] = v

    for n in range(1, n_steps + 1):
        t = n * dt

        # v_{n+1/2}
        v_half = v + 0.5 * dt * a
        # u_{n+1}
        u = u + dt * v_half
        # a_{n+1}
        a_new = -Minv @ (K @ u)
        # v_{n+1}
        v = v_half + 0.5 * dt * a_new

        a = a_new
        U_hist[n] = u
        V_hist[n] = v
        t_hist[n] = t

    return U_hist, V_hist, t_hist


def integrate_newmark_rayleigh(
    M: np.ndarray, K: np.ndarray, D: np.ndarray,
    u0: np.ndarray, v0: np.ndarray,
    dt: float, n_steps: int,
    force_fn=None,
    beta: float = 0.25, gamma: float = 0.5,
):
    """
    Newmark-β (average acceleration by default): stable for linear systems.
      M ü + D u̇ + K u = f(t)

    Deterministic, solves one linear system per step with constant Keff:
      Keff = K + a0 M + a1 D
    """
    dof = M.shape[0]
    u = u0.copy()
    v = v0.copy()

    # initial accel from equilibrium
    if force_fn is None:
        f0 = np.zeros(dof)
    else:
        f0 = np.asarray(force_fn(0.0), dtype=float).reshape(-1)
    a = np.linalg.solve(M, f0 - D @ v - K @ u)

    # Newmark coefficients
    a0c = 1.0 / (beta * dt * dt)
    a1c = gamma / (beta * dt)
    a2c = 1.0 / (beta * dt)
    a3c = 1.0 / (2.0 * beta) - 1.0
    a4c = gamma / beta - 1.0
    a5c = dt * (gamma / (2.0 * beta) - 1.0)

    Keff = K + a0c * M + a1c * D
    Keff = sym(Keff)
    # Factor once
    L = np.linalg.cholesky(Keff)
    def solveK(rhs: np.ndarray) -> np.ndarray:
        y = np.linalg.solve(L, rhs)
        return np.linalg.solve(L.T, y)

    U_hist = np.zeros((n_steps + 1, dof), dtype=float)
    V_hist = np.zeros((n_steps + 1, dof), dtype=float)
    t_hist = np.zeros(n_steps + 1, dtype=float)
    U_hist[0] = u
    V_hist[0] = v

    for n in range(1, n_steps + 1):
        t = n * dt
        if force_fn is None:
            f = np.zeros(dof)
        else:
            f = np.asarray(force_fn(t), dtype=float).reshape(-1)

        # effective load
        rhs = (
            f
            + M @ (a0c * u + a2c * v + a3c * a)
            + D @ (a1c * u + a4c * v + a5c * a)
        )
        u_new = solveK(rhs)

        a_new = a0c * (u_new - u) - a2c * v - a3c * a
        v_new = v + dt * ((1.0 - gamma) * a + gamma * a_new)

        u, v, a = u_new, v_new, a_new
        U_hist[n] = u
        V_hist[n] = v
        t_hist[n] = t

    return U_hist, V_hist, t_hist


# ----------------------------- excitations / probes -----------------------------
def excite_single_eigenmode(Ueig: np.ndarray, mode_idx: int, amp: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Pure eigenmode initial condition:
      u0 = amp * u_j
      v0 = 0
    """
    uj = Ueig[:, int(mode_idx)]
    u0 = amp * uj
    v0 = np.zeros_like(u0)
    return u0, v0


def excite_bloch_packet_axis(N: int, k0: float, sigma: float, amp: float, dof_axis: int = 0):
    """
    Axis-only wave packet on axis (0=w2,1=w3,2=w4):
      u(n) = amp * exp(-(n-n0)^2/(2 sigma^2)) * cos(k0*(n-n0))
    """
    n0 = N // 2
    u0 = np.zeros(3 * N, dtype=float)
    v0 = np.zeros(3 * N, dtype=float)
    for n in range(N):
        env = np.exp(-((n - n0) ** 2) / (2.0 * sigma * sigma))
        ph = np.cos(k0 * (n - n0))
        u0[3*n + dof_axis] = amp * env * ph
    return u0, v0


def excite_bloch_packet_target_mode(
    N: int, k0: float, sigma: float, amp: float,
    v_comp: np.ndarray,
):
    """
    Mode-targeted packet:
      vector at each site is proportional to v_comp (3,) (component-space eigenvector at k0)
      times envelope*cos(k0 x).
    This strongly reduces exciting the 'wrong' branch in mixed regimes.
    """
    v = np.asarray(v_comp, dtype=float).reshape(3)
    v = v / (np.linalg.norm(v) + 1e-30)

    n0 = N // 2
    u0 = np.zeros(3 * N, dtype=float)
    v0 = np.zeros(3 * N, dtype=float)
    for n in range(N):
        env = np.exp(-((n - n0) ** 2) / (2.0 * sigma * sigma))
        ph = np.cos(k0 * (n - n0))
        u0[3*n + 0] = amp * env * ph * v[0]
        u0[3*n + 1] = amp * env * ph * v[1]
        u0[3*n + 2] = amp * env * ph * v[2]
    return u0, v0


def generalized_mode_coordinate(M: np.ndarray, Ueig: np.ndarray, mode_idx: int, u_hist: np.ndarray) -> np.ndarray:
    """
    q(t) = u_mode^T M u(t)   where u_mode is M-orthonormal eigenvector.
    This is the cleanest scalar observable for the single-mode FFT test.
    """
    uj = Ueig[:, int(mode_idx)]
    mj = M @ uj
    return (u_hist @ mj).astype(float)


def dominant_k_from_snapshot(u: np.ndarray, N: int):
    """
    Dominant k-bin from rFFT power across components.
    Returns (k_idx, k_value)
    """
    u2 = u[0::3]; u3 = u[1::3]; u4 = u[2::3]
    U2k = np.fft.rfft(u2)
    U3k = np.fft.rfft(u3)
    U4k = np.fft.rfft(u4)
    pwr = (np.abs(U2k)**2 + np.abs(U3k)**2 + np.abs(U4k)**2)
    ki = int(np.argmax(pwr))
    k = float((2.0*np.pi/N) * ki)
    return ki, k


# ----------------------------- FFT: gold omega estimation -----------------------------
def _parabolic_peak(p: np.ndarray, i: int) -> float:
    """
    Parabolic interpolation around bin i (needs i-1,i,i+1 valid).
    Returns fractional bin offset delta in [-0.5,0.5] approx.
    """
    p1, p2, p3 = float(p[i-1]), float(p[i]), float(p[i+1])
    denom = (p1 - 2.0*p2 + p3)
    if abs(denom) < 1e-30:
        return 0.0
    delta = 0.5 * (p1 - p3) / denom
    return float(np.clip(delta, -0.5, 0.5))


def dominant_omega_from_timeseries_gold(x_t: np.ndarray, dt: float, window: str = "hann"):
    """
    Dominant angular frequency from time series using rFFT + window + parabolic peak interpolation.
    Returns omega_peak.
    """
    x = np.asarray(x_t, dtype=float)
    x = x - np.mean(x)

    n = len(x)
    if window == "hann":
        w = 0.5 - 0.5*np.cos(2.0*np.pi*np.arange(n)/max(1, n-1))
    elif window == "rect":
        w = np.ones(n)
    else:
        raise ValueError("window must be 'hann' or 'rect'.")

    xw = x * w
    Xf = np.fft.rfft(xw)
    pwr = np.abs(Xf)**2
    pwr[0] = 0.0

    i = int(np.argmax(pwr))
    if 1 <= i < len(pwr) - 1:
        delta = _parabolic_peak(pwr, i)
    else:
        delta = 0.0

    # frequency bin spacing: df = 1/(n*dt)
    f = (i + delta) / (n * dt)
    omega = 2.0 * np.pi * f
    return float(omega)


# ----------------------------- main (GS#11) -----------------------------
def main():
    TAG = "MMU GS#11"

    # ---------- config ----------
    N = 64
    a0 = 1.0
    gamma_a = 0.02
    w4_0 = 0.5
    m_diag = (1.0, 1.0, 1.0)

    # Regime
    acoustic_limit = False  # gapped default

    # stiffness params (single source of truth)
    K_PARAMS = dict(
        k2=1.0, k3=1.3, k4=1.31,
        k23=0.00, k24=0.02, k34=0.20,
        k_nn2=0.08, k_nn3=0.08, k_nn4=0.08,
        k_nn23=0.00, k_nn24=0.00, k_nn34=0.02,
    )

    # damping (Rayleigh)
    alpha_M = 0.0
    alpha_K = 0.0

    # integration controls
    steps_per_period = 80.0
    dt_scale = 0.25  # this is where you "set dt": dt = dt_auto * dt_scale
    n_periods_wmax = 50

    # test A (single eigenmode)
    seed_mode_idx = 0
    seed_mode_amp = 1e-3

    # test B (packet)
    packet_k_idx = 4
    packet_sigma = 6.0
    packet_amp = 5e-4
    packet_axis = 1  # w3
    packet_target_mode = True  # gold: use symbolic eigenvector at k0

    # measurement choices
    probe_site = N // 2  # used only for legacy probes; Test A uses generalized coordinate

    # ---------- build matrices ----------
    M, K, a_vak, scale, Kcell0, Knn0 = build_global_matrices_ring(
        N,
        m_diag=m_diag,
        a0=a0, gamma_a=gamma_a, w4_0=w4_0,
        acoustic_limit=acoustic_limit,
        **K_PARAMS
    )

    # ---------- FAT tests ----------
    assert np.allclose(M, M.T, atol=1e-12), "M must be symmetric."
    assert np.allclose(K, K.T, atol=1e-12), "K must be symmetric."
    assert is_pos_def(M), "M must be positive definite."
    if acoustic_limit:
        assert is_pos_semidef(K, tol=1e-12), "K must be positive semidefinite in acoustic limit."
    else:
        assert is_pos_def(K), "K must be positive definite in gapped regime."

    print_matrix_sanity(TAG, N, a_vak, a0, gamma_a, w4_0, scale, Kcell0, Knn0, K)

    # ---------- eigen solve ----------
    lam, Ueig, omega, G = generalized_eigh(K, M)
    omega_max = float(np.max(omega))
    eigen_checks(TAG, K, M, lam, Ueig, G, n_check=12, acoustic_limit=acoustic_limit)

    # If acoustic: choose first non-null mode for Test A
    if acoustic_limit:
        nz = np.where(omega > 1e-10)[0]
        if len(nz) == 0:
            raise RuntimeError("No nonzero modes found in acoustic_limit run.")
        seed_mode_idx = int(nz[0])

    # ---------- dt selection ----------
    dt_auto = stable_dt_from_omegamax(omega_max, steps_per_period=steps_per_period)
    dt = dt_auto * dt_scale
    T_total = (2.0 * np.pi / omega_max) * n_periods_wmax
    n_steps = int(np.ceil(T_total / dt))

    print(f"=== {TAG} — TIME STEP / DAMPING ===")
    print(f"  omega_max = {omega_max:.6f}")
    print(f"  dt = {dt:.6e}  (auto={dt_auto:.6e}, scale={dt_scale})")
    print(f"  Rayleigh damping: alpha_M={alpha_M}, alpha_K={alpha_K}")
    print(f"  total time ~ {n_steps*dt:.3f}  steps={n_steps}")
    print()

    # ---------- damping matrix ----------
    D = rayleigh_damping_matrix(M, K, alpha_M, alpha_K)

    # Choose integrator
    undamped_unforced = (alpha_M == 0.0 and alpha_K == 0.0)
    if undamped_unforced:
        integrator_name = "Velocity-Verlet (symplectic, undamped)"
    else:
        integrator_name = "Newmark-β (β=1/4,γ=1/2, Rayleigh damping)"
    print(f"=== {TAG} — INTEGRATOR ===")
    print(f"  {integrator_name}")
    print()

    # ---------- TEST A: single eigenmode ----------
    u0, v0 = excite_single_eigenmode(Ueig, mode_idx=seed_mode_idx, amp=seed_mode_amp)

    if undamped_unforced:
        U_hist, V_hist, t_hist = integrate_verlet_undamped(M, K, u0, v0, dt, n_steps)
    else:
        U_hist, V_hist, t_hist = integrate_newmark_rayleigh(M, K, D, u0, v0, dt, n_steps, force_fn=None)

    # Energy audit
    E = np.array([total_energy(M, K, U_hist[i], V_hist[i]) for i in range(len(t_hist))], dtype=float)
    E0 = float(E[0])
    rel = (E - E0) / (abs(E0) + 1e-30)

    print(f"=== {TAG} — ENERGY AUDIT (Test A: single eigenmode) ===")
    print(f"  E0 = {E0:.6e}")
    print(f"  max(E)-min(E) = {(float(np.max(E)) - float(np.min(E))):.6e}")
    print(f"  max|ΔE/E0| = {float(np.max(np.abs(rel))):.3e}")
    if undamped_unforced:
        print("  expected: ~constant energy (undamped). (symplectic should be tight)")
    else:
        # monotonic check (allow tiny numerical eps)
        mono = bool(np.all(np.diff(E) <= 1e-12))
        print(f"  expected: non-increasing energy (damped). monotone={mono}")
    print()

    # FFT mode check: use generalized coordinate q(t) = u_j^T M u(t)
    q_t = generalized_mode_coordinate(M, Ueig, seed_mode_idx, U_hist)
    omega_fft = dominant_omega_from_timeseries_gold(q_t, dt=dt, window="hann")
    omega_true = float(omega[seed_mode_idx])

    print(f"=== {TAG} — FFT MODE CHECK (Test A) ===")
    print(f"  excited mode idx = {seed_mode_idx}")
    print(f"  omega_true = {omega_true:.6f}")
    print(f"  omega_fft  = {omega_fft:.6f}   (gold FFT: window + parabolic peak)")
    print(f"  abs error  = {abs(omega_fft - omega_true):.3e}")
    print()

    # ---------- TEST B: Bloch wave packet ----------
    k0 = float((2.0 * np.pi / N) * packet_k_idx)
    omg_sym, V_sym = symbol_generalized_eigs(k0, Kcell0, Knn0, scale, m_diag=m_diag)

    if packet_target_mode:
        # choose the symbolic branch that best matches the chosen axis (rough heuristic)
        # If packet_axis=1 (w3), pick mode with largest |v_w3|^2
        fracs = []
        for m in range(3):
            v = V_sym[:, m].copy()
            v = v / (np.linalg.norm(v) + 1e-30)
            fracs.append(float(v[packet_axis] * v[packet_axis]))
        m_pick = int(np.argmax(fracs))
        v_pick = V_sym[:, m_pick].copy()
        u0p, v0p = excite_bloch_packet_target_mode(N, k0, packet_sigma, packet_amp, v_pick)
        target_info = f"mode-targeted using symbolic mode {m_pick} (omega={omg_sym[m_pick]:.6f})"
    else:
        u0p, v0p = excite_bloch_packet_axis(N, k0, packet_sigma, packet_amp, dof_axis=packet_axis)
        target_info = f"axis-only packet on axis={packet_axis}"

    if undamped_unforced:
        U_hist2, V_hist2, t_hist2 = integrate_verlet_undamped(M, K, u0p, v0p, dt, n_steps)
    else:
        U_hist2, V_hist2, t_hist2 = integrate_newmark_rayleigh(M, K, D, u0p, v0p, dt, n_steps, force_fn=None)

    # measure k from early snapshot
    snap_i = min(50, n_steps)
    ki_meas, k_meas = dominant_k_from_snapshot(U_hist2[snap_i], N=N)

    # measure omega at a legacy probe (single DOF) but with gold FFT
    probe_axis = packet_axis
    probe_idx = 3 * probe_site + probe_axis
    x_t = U_hist2[:, probe_idx]
    omega_fft2 = dominant_omega_from_timeseries_gold(x_t, dt=dt, window="hann")

    print(f"=== {TAG} — BLOCH k-PACKET TEST (Test B) ===")
    print(f"  injected: k_idx={packet_k_idx}  k0={k0:.6f}   ({target_info})")
    print(f"  measured: k_idx={ki_meas}      k ={k_meas:.6f}")
    print(f"  omega_fft(probe) = {omega_fft2:.6f}   (gold FFT)")
    print(f"  omega_sym(k0) = ({omg_sym[0]:.6f}, {omg_sym[1]:.6f}, {omg_sym[2]:.6f})")
    print("  NOTE: omega_fft should match one of the three symbolic branches (depending on excitation).")
    print()

    print(f"=== {TAG} — SYMBOLIC MIXING @ k0 (Test B) ===")
    print("  mode  omega     |v|^2 fractions (w2,w3,w4)")
    for m in range(3):
        v = V_sym[:, m].copy()
        v = v / (np.linalg.norm(v) + 1e-30)
        frac = v * v
        print(f"   {m:1d}   {omg_sym[m]:7.6f}   ({frac[0]:.2f},{frac[1]:.2f},{frac[2]:.2f})")
    print()

    # ---------- final note ----------
    print(f"=== {TAG} — NOTE ===")
    if acoustic_limit:
        print("acoustic_limit=True => expect ω(k=0)=0 null modes; mode test skips nulls.")
    else:
        print("gapped regime => ω(k=0)>0; eigenmode FFT check should lock sharply to omega_true.")
    print("Gold upgrades used here: symplectic undamped integrator + generalized-coordinate FFT + peak interpolation.")
    print("If you enable damping (alpha_M/alpha_K), code switches to Newmark-β and energy should be non-increasing.")
    print()


if __name__ == "__main__":
    main()
