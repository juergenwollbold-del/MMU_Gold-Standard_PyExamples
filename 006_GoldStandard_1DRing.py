"""
MMU GS#6 — EIGEN + TIME (ring, periodic BC) — GOLD STANDARD

Goal
- 1D nearest-neighbor ring lattice, N sites (periodic BC)
- 3 DOF/site: (w2,w3,w4)
- Canonical stiffness scaling: K(a) = K0 / a^3 with a_vak = a0 + gamma_a*w4_0
- Eigen dispersion ω(k) + polarization + branch-separated summary
- Optional time-domain drive/readout (Velocity-Verlet)

Gold-Standard requirements implemented
- Single source of truth for parameters (no hidden overrides)
- Symmetry checks for M,K (hard fail if violated)
- Positive definiteness checks (Cholesky) for M and K (hard fail)
- Generalized eigen-solve via symmetric transform:
    K u = ω^2 M u  =>  A y = ω^2 y with A = M^{-1/2} K M^{-1/2}, u = M^{-1/2} y
- Robust k-mapping using rFFT on each component (u2,u3,u4) and summed power
- Branch classification by dominant polarization component
- Deterministic, non-duplicated prints
- Explicit sanity prints of on-site couplings K[0,2], K[1,2] to catch “k34=0 but still mixed” bugs
"""

from __future__ import annotations
import numpy as np


# ----------------------------- numerics helpers -----------------------------
def sym(A: np.ndarray) -> np.ndarray:
    return 0.5 * (A + A.T)


def is_pos_def(A: np.ndarray) -> bool:
    try:
        np.linalg.cholesky(A)
        return True
    except np.linalg.LinAlgError:
        return False


def assert_symmetric(A: np.ndarray, name: str, atol: float = 1e-12) -> None:
    if not np.allclose(A, A.T, atol=atol):
        err = np.max(np.abs(A - A.T))
        raise AssertionError(f"{name} must be symmetric. max|A-A^T|={err:.3e}")


def generalized_eigh(K: np.ndarray, M: np.ndarray):
    """
    Solve K u = λ M u with K,M symmetric and M positive definite.
    Returns: lam (ascending), U (columns are eigenvectors u), omega = sqrt(lam)
    """
    # Cholesky factorization: M = L L^T
    L = np.linalg.cholesky(M)
    Linv = np.linalg.inv(L)

    # A = M^{-1/2} K M^{-1/2} = Linv K Linv^T
    A = sym(Linv @ K @ Linv.T)

    lam, Y = np.linalg.eigh(A)  # ascending
    lam = np.maximum(lam, 0.0)
    omega = np.sqrt(lam)

    # Back-transform: u = M^{-1/2} y = Linv^T y
    U = Linv.T @ Y
    return lam, U, omega


# ----------------------------- model builders -----------------------------
def build_global_matrices_ring(
    N: int,
    *,
    m_diag=(1.0, 1.0, 1.0),
    # base (unscaled) on-site stiffness (includes cross-couplings)
    k2=1.0, k3=1.3, k4=1.31, k23=0.0, k24=0.02, k34=0.00,
    # nearest-neighbor coupling (per axis; NN off-diags zero)
    k_nn2=0.08, k_nn3=0.08, k_nn4=0.08,
    # geometry / prestress
    a0=1.0, gamma_a=0.02, w4_0=0.5,
):
    """
    Build global M,K for a 1D ring of N sites, 3 DOF/site: (w2,w3,w4).
    Periodic BC: each site couples to left=(n-1)%N and right=(n+1)%N.

    Convention (discrete Laplacian per axis):
      K[n,n]   += 2*Knn
      K[n,n±1] += -Knn
    """
    if N < 3:
        raise ValueError("N must be >= 3 for a meaningful ring.")

    dof = 3 * N

    a_vak = float(a0 + gamma_a * w4_0)
    if not (a_vak > 0.0):
        raise ValueError("a_vak must be > 0 (check a0, gamma_a, w4_0).")

    scale = 1.0 / (a_vak ** 3)

    # On-site block (scaled)
    Kcell0 = np.array(
        [[k2,  k23, k24],
         [k23, k3,  k34],
         [k24, k34, k4]],
        dtype=float
    )
    Kcell = Kcell0 * scale

    # NN block (scaled, diagonal only)
    Knn0 = np.diag([k_nn2, k_nn3, k_nn4]).astype(float)
    Knn = Knn0 * scale

    M = np.zeros((dof, dof), dtype=float)
    K = np.zeros((dof, dof), dtype=float)

    m2, m3, m4 = map(float, m_diag)

    for n in range(N):
        idx = slice(3*n, 3*n+3)
        M[idx, idx] = np.diag([m2, m3, m4])

        # on-site + ring Laplacian diagonal
        K[idx, idx] += Kcell + 2.0 * Knn

        # neighbors (periodic)
        nL = (n - 1) % N
        nR = (n + 1) % N
        idxL = slice(3*nL, 3*nL+3)
        idxR = slice(3*nR, 3*nR+3)

        K[idx, idxL] += -Knn
        K[idx, idxR] += -Knn

    # enforce exact symmetry numerically
    K = sym(K)
    M = sym(M)

    return M, K, a_vak, scale, Kcell0, Knn0


# ----------------------------- eigen analysis helpers -----------------------------
def mode_polarization(U: np.ndarray) -> np.ndarray:
    """
    Polarization fractions per mode via sum(u_axis^2).
    Returns pol[m] = (p2,p3,p4) with p2+p3+p4=1.
    """
    nmode = U.shape[1]
    pol = np.zeros((nmode, 3), dtype=float)

    for m in range(nmode):
        u = U[:, m]
        u2 = u[0::3]
        u3 = u[1::3]
        u4 = u[2::3]

        e2 = float(np.sum(u2*u2))
        e3 = float(np.sum(u3*u3))
        e4 = float(np.sum(u4*u4))
        et = e2 + e3 + e4 + 1e-30

        pol[m, :] = (e2/et, e3/et, e4/et)

    return pol


def mode_k_map(U: np.ndarray, N: int, *, ignore_k0: bool = False):
    """
    Map each mode to dominant ring wave-number using rFFT power on each component.
    Uses summed power |FFT(u2)|^2 + |FFT(u3)|^2 + |FFT(u4)|^2 on rFFT bins.
    """
    nmode = U.shape[1]

    ks_full = (2.0*np.pi/N) * np.arange(N)
    ks_r = ks_full[:N//2 + 1]  # rFFT bins

    mode_k = np.zeros(nmode, dtype=float)
    mode_k_idx = np.zeros(nmode, dtype=int)

    for m in range(nmode):
        u = U[:, m]
        u2 = u[0::3]
        u3 = u[1::3]
        u4 = u[2::3]

        U2k = np.fft.rfft(u2)
        U3k = np.fft.rfft(u3)
        U4k = np.fft.rfft(u4)

        pwr = (np.abs(U2k)**2 + np.abs(U3k)**2 + np.abs(U4k)**2)
        if ignore_k0:
            pwr[0] = 0.0

        k_idx = int(np.argmax(pwr))
        mode_k_idx[m] = k_idx
        mode_k[m] = float(ks_r[k_idx])

    return mode_k, mode_k_idx


def branch_label(pol_row: np.ndarray) -> str:
    j = int(np.argmax(pol_row))
    return ("w2", "w3", "w4")[j]


def print_gs6_matrix_sanity(N, a_vak, a0, gamma_a, w4_0, scale, K, Kcell0, Knn0):
    print("=== MMU GS#6 — MATRIX SANITY ===")
    print(f"N={N}  a_vak={a_vak:.6f}  (a0={a0}, gamma_a={gamma_a}, w4_0={w4_0})")
    print(f"scale = 1/a_vak^3 = {scale:.9f}")
    print("Unscaled on-site Kcell0:\n", Kcell0)
    print("Unscaled NN Knn0:\n", Knn0)
    print("Scaled on-site K block (site 0):\n", K[0:3, 0:3])
    print("Scaled couplings: K[0,2] (w2-w4) =", float(K[0, 2]),
          "  K[1,2] (w3-w4) =", float(K[1, 2]))
    print()


def print_gs6_eigen_summary(N, omega, mode_k, pol, n_low=12):
    idx_sort = np.argsort(omega)
    print("=== MMU GS#6 — EIGEN DISPERSION (ring) ===")
    print("lowest modes:  rank  idx   k       omega      pol(w2,w3,w4)  branch")
    for r in range(min(n_low, len(idx_sort))):
        i = int(idx_sort[r])
        p = pol[i]
        b = branch_label(p)
        print(f"{r:2d}:        {i:3d}  {mode_k[i]:.3f}  {omega[i]:.6f}   ({p[0]:.2f},{p[1]:.2f},{p[2]:.2f})   {b}")
    print()


def print_gs6_branch_tables(omega, mode_k, pol, per_branch=8):
    branches = {"w2": [], "w3": [], "w4": []}
    for i in range(len(omega)):
        branches[branch_label(pol[i])].append(i)

    print("=== MMU GS#6 — BRANCH-SEPARATED LOWEST MODES ===")
    for b in ("w2", "w3", "w4"):
        idx = np.array(branches[b], dtype=int)
        if idx.size == 0:
            print(f"[{b}] no modes found\n")
            continue
        idx = idx[np.argsort(omega[idx])]
        print(f"[{b}] lowest {min(per_branch, idx.size)} modes:")
        print("  rank  idx   k       omega      pol(w2,w3,w4)")
        for r in range(min(per_branch, idx.size)):
            i = int(idx[r])
            p = pol[i]
            print(f"  {r:2d}:  {i:3d}  {mode_k[i]:.3f}  {omega[i]:.6f}   ({p[0]:.2f},{p[1]:.2f},{p[2]:.2f})")
        print()
    print()


# ----------------------------- time domain -----------------------------
def vv_step(Minv, C, K, w, v, F, dt):
    """Velocity-Verlet step for: M wdd + C wd + K w = F."""
    a0 = Minv @ (F - C @ v - K @ w)
    w1 = w + v * dt + 0.5 * a0 * (dt * dt)
    a1 = Minv @ (F - C @ v - K @ w1)
    v1 = v + 0.5 * (a0 + a1) * dt
    return w1, v1


# ----------------------------- main -----------------------------
def main():
    # ---------- config ----------
    N = 64

    # prestress background (only used to define a_vak; linearized deltas are simulated)
    w2_0 = 0.0
    w3_0 = 0.2
    w4_0 = 0.5

    # geometry coupling
    a0 = 1.0
    gamma_a = 0.02

    # stiffness params (SINGLE source of truth)
    # NOTE: if you set k34=0.0 here, the sanity print must show K[1,2] ~ 0 (up to ~1e-15).
    K_PARAMS = dict(
        k2=1.0, k3=1.3, k4=1.31,
        k23=0.0, k24=0.02, k34=0.00,     # <-- set to 0.00 for “no w3-w4 coupling”
        k_nn2=0.08, k_nn3=0.08, k_nn4=0.08
    )

    # masses
    m_diag = (1.0, 1.0, 1.0)

    # damping (small uniform)
    damp = 0.002

    # toggles
    DO_EIGEN = True
    DO_TIME = True

    # ---------- build matrices ----------
    M, K, a_vak, scale, Kcell0, Knn0 = build_global_matrices_ring(
        N,
        m_diag=m_diag,
        a0=a0, gamma_a=gamma_a, w4_0=w4_0,
        **K_PARAMS
    )

    C = np.eye(3*N) * float(damp)

    # ---------- FAT tests (must-pass) ----------
    assert_symmetric(K, "K")
    assert_symmetric(M, "M")
    if not is_pos_def(M):
        raise AssertionError("M must be positive definite.")
    if not is_pos_def(K):
        raise AssertionError("K must be positive definite (stability fail).")

    # ---------- sanity print ----------
    print_gs6_matrix_sanity(N, a_vak, a0, gamma_a, w4_0, scale, K, Kcell0, Knn0)

    # ---------- (A) eigen dispersion ----------
    if DO_EIGEN:
        lam, U, omega = generalized_eigh(K, M)
        pol = mode_polarization(U)
        mode_k, _ = mode_k_map(U, N, ignore_k0=False)

        print_gs6_eigen_summary(N, omega, mode_k, pol, n_low=12)
        print_gs6_branch_tables(omega, mode_k, pol, per_branch=8)

    # ---------- (B) time-domain ----------
    if DO_TIME:
        Minv = np.linalg.inv(M)

        dt = 0.02
        T = 800.0
        steps = int(T / dt)

        # state variables are DELTAS around prestress background
        w = np.zeros(3*N, dtype=float)
        v = np.zeros(3*N, dtype=float)

        # drive
        n_drive = 0
        drive_amp = 0.02
        drive_fHz = 0.06
        drive_w = 2.0 * np.pi * drive_fHz

        def force_vec(t: float) -> np.ndarray:
            F = np.zeros(3*N, dtype=float)
            f2 = drive_amp * np.sin(drive_w * t)
            F[3*n_drive:3*n_drive+3] = np.array([f2, 0.0, 0.0], dtype=float)
            return F

        # readout at opposite site
        n_out = (N // 2) % N
        out = np.zeros((steps, 3), dtype=float)
        E = np.zeros(steps, dtype=float)

        for i in range(steps):
            t = i * dt
            F = force_vec(t)
            w, v = vv_step(Minv, C, K, w, v, F, dt)

            out[i, :] = w[3*n_out:3*n_out+3]
            E[i] = 0.5*(v @ (M @ v)) + 0.5*(w @ (K @ w))

        win = slice(int(0.7 * steps), steps)
        rms_out = np.sqrt(np.mean(out[win, :]**2, axis=0))

        print("=== MMU GS#6 — TIME DOMAIN (ring) ===")
        print(f"N={N}  dt={dt}  T={T}  steps={steps}")
        print(f"Prestress (not integrated): w2_0={w2_0}  w3_0={w3_0}  w4_0={w4_0}")
        print(f"Geometry: a_vak = a0 + gamma_a*w4_0 = {a_vak:.6f}  (a0={a0}, gamma_a={gamma_a})")
        print(f"Drive: amp={drive_amp}  fHz={drive_fHz}  site={n_drive}  axis=w2")
        print(f"Readout site: {n_out} (opposite)")
        print("Readout RMS (w2,w3,w4):", rms_out)
        print("Energy stats (min,max):", float(E.min()), float(E.max()))
        print()


if __name__ == "__main__":
    main()
