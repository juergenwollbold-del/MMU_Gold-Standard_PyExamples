"""
MMU GS#7 — MATRIX SANITY + EIGEN DISPERSION + GROUP VELOCITY (ring, periodic BC)
GOLD STANDARD

What’s new vs GS#6
- Adds hard M-orthonormality check: U^T M U ≈ I
- Adds eigen-residual check: ||K u - λ M u|| / (||K u||+||λ M u||)
- Computes branch-wise dispersion ω(k) on rFFT k-bins (0..π)
- Computes group velocity v_g(k)=dω/dk per branch using finite differences
- Robust handling of ±k degeneracy by aggregating per k-bin

Model
- 1D nearest-neighbor ring lattice, N sites, 3 DOF/site: (w2,w3,w4)
- Canonical stiffness scaling: K(a) = K0 / a^3 with a_vak = a0 + gamma_a*w4_0
- On-site Kcell + ring Laplacian (discrete) per axis
"""

from __future__ import annotations
import numpy as np


# ----------------------------- helpers -----------------------------
def sym(A: np.ndarray) -> np.ndarray:
    return 0.5 * (A + A.T)


def is_pos_def(A: np.ndarray) -> bool:
    try:
        np.linalg.cholesky(A)
        return True
    except np.linalg.LinAlgError:
        return False


def generalized_eigh(K: np.ndarray, M: np.ndarray):
    """
    Solve K u = λ M u with K,M symmetric and M positive definite.
    Correct symmetric transform:
      M = L L^T
      A = L^{-1} K L^{-T}
      A y = λ y
      u = L^{-T} y

    Returns:
      lam (ascending), U (columns are eigenvectors u), omega = sqrt(lam)
    """
    L = np.linalg.cholesky(M)
    Linv = np.linalg.inv(L)

    A = Linv @ K @ Linv.T
    A = sym(A)

    lam, Y = np.linalg.eigh(A)
    lam = np.maximum(lam, 0.0)
    omega = np.sqrt(lam)

    U = Linv.T @ Y
    return lam, U, omega


def build_global_matrices_ring(
    N: int,
    m_diag=(1.0, 1.0, 1.0),
    # base (unscaled) on-site stiffness
    k2=1.0, k3=1.3, k4=1.31, k23=0.0, k24=0.02, k34=0.0,
    # nearest-neighbor coupling (diag only)
    k_nn2=0.08, k_nn3=0.08, k_nn4=0.08,
    # geometry / prestress
    a0=1.0, gamma_a=0.02, w4_0=0.5,
):
    """
    Build global M,K for 1D ring with periodic BC.
    Discrete Laplacian convention per axis:
      K[n,n]     += 2*Knn
      K[n,n±1]   += -Knn
    Total on-site block becomes: Kcell + 2*Knn.
    """
    dof = 3 * N

    a_vak = a0 + gamma_a * w4_0
    if a_vak <= 0.0:
        raise ValueError("a_vak must be > 0 (check gamma_a, w4_0).")

    scale = 1.0 / (a_vak ** 3)

    Kcell0 = np.array(
        [[k2,  k23, k24],
         [k23, k3,  k34],
         [k24, k34, k4]],
        dtype=float
    )
    Knn0 = np.diag([k_nn2, k_nn3, k_nn4]).astype(float)

    Kcell = Kcell0 * scale
    Knn = Knn0 * scale

    M = np.zeros((dof, dof), dtype=float)
    K = np.zeros((dof, dof), dtype=float)

    m2, m3, m4 = m_diag

    for n in range(N):
        idx = slice(3*n, 3*n+3)
        M[idx, idx] = np.diag([m2, m3, m4])

        # on-site (Kcell) + laplacian diagonal
        K[idx, idx] += Kcell + 2.0 * Knn

        # periodic neighbors
        nL = (n - 1) % N
        nR = (n + 1) % N
        idxL = slice(3*nL, 3*nL+3)
        idxR = slice(3*nR, 3*nR+3)

        K[idx, idxL] += -Knn
        K[idx, idxR] += -Knn

    return sym(M), sym(K), a_vak, scale, Kcell0, Knn0


def mode_polarization(U: np.ndarray):
    """Polarization fractions per mode: sum(u_axis^2) / total."""
    nmode = U.shape[1]
    pol = np.zeros((nmode, 3), dtype=float)
    for m in range(nmode):
        u = U[:, m]
        u2 = u[0::3]; u3 = u[1::3]; u4 = u[2::3]
        e2 = float(np.sum(u2*u2))
        e3 = float(np.sum(u3*u3))
        e4 = float(np.sum(u4*u4))
        et = e2 + e3 + e4 + 1e-30
        pol[m, :] = (e2/et, e3/et, e4/et)
    return pol


def branch_label(pol_row: np.ndarray) -> str:
    j = int(np.argmax(pol_row))
    return ("w2", "w3", "w4")[j]


def mode_k_map(U: np.ndarray, N: int, ignore_k0: bool = False):
    """
    Map each mode to a dominant rFFT bin index and k value.
    Power: |FFT(u2)|^2 + |FFT(u3)|^2 + |FFT(u4)|^2
    """
    nmode = U.shape[1]
    ks_full = (2.0*np.pi/N) * np.arange(N)
    ks_r = ks_full[:N//2+1]  # 0..Nyquist
    mode_k = np.zeros(nmode, dtype=float)
    mode_k_idx = np.zeros(nmode, dtype=int)

    for m in range(nmode):
        u = U[:, m]
        u2 = u[0::3]; u3 = u[1::3]; u4 = u[2::3]

        U2k = np.fft.rfft(u2)
        U3k = np.fft.rfft(u3)
        U4k = np.fft.rfft(u4)

        pwr = (np.abs(U2k)**2 + np.abs(U3k)**2 + np.abs(U4k)**2)
        if ignore_k0:
            pwr[0] = 0.0

        k_idx = int(np.argmax(pwr))
        mode_k_idx[m] = k_idx
        mode_k[m] = float(ks_r[k_idx])

    return mode_k, mode_k_idx, ks_r


# ----------------------------- GS#7 diagnostics -----------------------------
def check_M_orthonormality(U: np.ndarray, M: np.ndarray):
    """
    For generalized eigenproblem, a common strong check is:
      G = U^T M U  should be ~ I (if eigenvectors are normalized appropriately).
    We compute the deviation metrics (not forcing normalization).
    """
    G = U.T @ (M @ U)
    I = np.eye(G.shape[0])
    err = G - I
    max_abs = float(np.max(np.abs(err)))
    fro = float(np.linalg.norm(err, ord="fro"))
    return max_abs, fro, G


def eigen_residuals(K: np.ndarray, M: np.ndarray, lam: np.ndarray, U: np.ndarray, n_check: int = 12):
    """
    Residual per mode:
      r = K u - λ M u
      rel = ||r|| / (||K u|| + ||λ M u|| + eps)
    """
    nmode = U.shape[1]
    idx = np.argsort(lam)[:min(n_check, nmode)]
    rels = []
    for i in idx:
        u = U[:, i]
        Ku = K @ u
        Mu = M @ u
        r = Ku - lam[i] * Mu
        denom = np.linalg.norm(Ku) + np.linalg.norm(lam[i] * Mu) + 1e-30
        rel = float(np.linalg.norm(r) / denom)
        rels.append((int(i), rel))
    return rels


# ----------------------------- GS#7 dispersion + group velocity -----------------------------
def aggregate_branch_dispersion(
    omega: np.ndarray,
    pol: np.ndarray,
    mode_k_idx: np.ndarray,
    ks_r: np.ndarray,
    branch: str,
):
    """
    Build a branch dispersion ω(k) on rFFT bins by aggregating modes:
    - keep only modes whose dominant polarization branch matches
    - for each k-bin, take the *lowest ω* among modes mapped to that bin

    Returns arrays: k_vals, w_vals, counts
    """
    nb = len(ks_r)
    w_min = np.full(nb, np.inf, dtype=float)
    counts = np.zeros(nb, dtype=int)

    for i in range(len(omega)):
        if branch_label(pol[i]) != branch:
            continue
        ki = int(mode_k_idx[i])
        counts[ki] += 1
        if omega[i] < w_min[ki]:
            w_min[ki] = float(omega[i])

    mask = np.isfinite(w_min)
    k_vals = ks_r[mask]
    w_vals = w_min[mask]
    c_vals = counts[mask]
    return k_vals, w_vals, c_vals


def group_velocity(k: np.ndarray, w: np.ndarray):
    """
    v_g = dω/dk by finite differences on (k,w) samples.
    Handles non-uniform coverage robustly.
    """
    if len(k) < 2:
        return np.array([], dtype=float)

    vg = np.zeros_like(w, dtype=float)
    # interior: central diff
    for i in range(1, len(k) - 1):
        dk = (k[i+1] - k[i-1])
        vg[i] = (w[i+1] - w[i-1]) / (dk + 1e-30)
    # endpoints: forward/backward
    vg[0] = (w[1] - w[0]) / ((k[1] - k[0]) + 1e-30)
    vg[-1] = (w[-1] - w[-2]) / ((k[-1] - k[-2]) + 1e-30)
    return vg


def print_gs7_matrix_sanity(N, a_vak, a0, gamma_a, w4_0, scale, Kcell0, Knn0, K):
    print("=== MMU GS#7 — MATRIX SANITY ===")
    print(f"N={N}  a_vak={a_vak:.6f}  (a0={a0}, gamma_a={gamma_a}, w4_0={w4_0})")
    print(f"scale = 1/a_vak^3 = {scale:.9f}")
    print("Unscaled on-site Kcell0:\n", Kcell0)
    print("Unscaled NN Knn0:\n", Knn0)
    print("Scaled on-site K block (site 0):\n", K[0:3, 0:3])
    print(
        "Scaled couplings:",
        f"K[0,2] (w2-w4) = {float(K[0,2])}  ",
        f"K[1,2] (w3-w4) = {float(K[1,2])}"
    )
    print()


def print_gs7_eigen_lowest(omega, mode_k, pol, n_low=12):
    idx_sort = np.argsort(omega)
    print("=== MMU GS#7 — EIGEN DISPERSION (ring) ===")
    print("lowest modes:  rank  idx   k       omega      pol(w2,w3,w4)  branch")
    for r in range(min(n_low, len(idx_sort))):
        i = int(idx_sort[r])
        p = pol[i]
        b = branch_label(p)
        print(f"{r:2d}:        {i:3d}  {mode_k[i]:.3f}  {omega[i]:.6f}   ({p[0]:.2f},{p[1]:.2f},{p[2]:.2f})   {b}")
    print()


def print_gs7_branch_lowest(omega, mode_k, pol, per_branch=8):
    branches = {"w2": [], "w3": [], "w4": []}
    for i in range(len(omega)):
        branches[branch_label(pol[i])].append(i)

    print("=== MMU GS#7 — BRANCH-SEPARATED LOWEST MODES ===")
    for b in ("w2", "w3", "w4"):
        idx = np.array(branches[b], dtype=int)
        idx = idx[np.argsort(omega[idx])]
        print(f"[{b}] lowest {min(per_branch, idx.size)} modes:")
        print("  rank  idx   k       omega      pol(w2,w3,w4)")
        for r in range(min(per_branch, idx.size)):
            i = int(idx[r])
            p = pol[i]
            print(f"  {r:2d}:  {i:3d}  {mode_k[i]:.3f}  {omega[i]:.6f}   ({p[0]:.2f},{p[1]:.2f},{p[2]:.2f})")
        print()
    print()


def print_gs7_dispersion_and_vg(branch: str, k_vals, w_vals, c_vals, vg_vals, n_show: int = 12):
    print(f"=== MMU GS#7 — DISPERSION + GROUP VELOCITY [{branch}] ===")
    print("  k        omega      v_g=dω/dk    count(modes mapped)")
    m = min(n_show, len(k_vals))
    for i in range(m):
        print(f"  {k_vals[i]:.3f}   {w_vals[i]:.6f}   {vg_vals[i]: .6f}     {int(c_vals[i])}")
    if len(k_vals) > m:
        print(f"  ... ({len(k_vals)-m} more k-bins)")
    print()


# ----------------------------- main (GS#7) -----------------------------
def main():
    # ---------- config ----------
    N = 64

    # prestress background (linearized around this point)
    w4_0 = 0.5

    # geometry coupling
    a0 = 1.0
    gamma_a = 0.02

    # stiffness params (single source of truth)
    K_PARAMS = dict(
        k2=1.0, k3=1.3, k4=1.31,
        k23=0.0, k24=0.02, k34=0.0,   # set k34 here
        k_nn2=0.08, k_nn3=0.08, k_nn4=0.08
    )

    # masses
    m_diag = (1.0, 1.0, 1.0)

    # toggles
    DO_EIGEN = True
    DO_GV = True

    # ---------- build matrices ----------
    M, K, a_vak, scale, Kcell0, Knn0 = build_global_matrices_ring(
        N,
        m_diag=m_diag,
        a0=a0, gamma_a=gamma_a, w4_0=w4_0,
        **K_PARAMS
    )

    # ---------- FAT tests (must-pass) ----------
    assert np.allclose(K, K.T, atol=1e-12), "K must be symmetric."
    assert np.allclose(M, M.T, atol=1e-12), "M must be symmetric."
    assert is_pos_def(M), "M must be positive definite."
    assert is_pos_def(K), "K must be positive definite (stability fail)."

    # matrix sanity print
    print_gs7_matrix_sanity(N, a_vak, a0, gamma_a, w4_0, scale, Kcell0, Knn0, K)

    # ---------- eigen analysis ----------
    if DO_EIGEN:
        lam, U, omega = generalized_eigh(K, M)
        pol = mode_polarization(U)
        mode_k, mode_k_idx, ks_r = mode_k_map(U, N, ignore_k0=False)

        print_gs7_eigen_lowest(omega, mode_k, pol, n_low=12)
        print_gs7_branch_lowest(omega, mode_k, pol, per_branch=8)

        # ---- GS#7 added checks ----
        max_abs, fro, _G = check_M_orthonormality(U, M)
        rels = eigen_residuals(K, M, lam, U, n_check=12)

        print("=== MMU GS#7 — EIGEN CHECKS ===")
        print("M-orthonormality (U^T M U ≈ I):")
        print(f"  max|G-I| = {max_abs:.3e}   fro||G-I|| = {fro:.3e}")
        print("Eigen residuals (lowest 12 by λ): idx : rel_residual")
        for (i, rr) in rels:
            print(f"  {i:3d} : {rr:.3e}")
        print()

        # ---------- dispersion + group velocity ----------
        if DO_GV:
            for b in ("w2", "w3", "w4"):
                k_vals, w_vals, c_vals = aggregate_branch_dispersion(
                    omega=omega,
                    pol=pol,
                    mode_k_idx=mode_k_idx,
                    ks_r=ks_r,
                    branch=b,
                )

                # ensure increasing k
                order = np.argsort(k_vals)
                k_vals = k_vals[order]
                w_vals = w_vals[order]
                c_vals = c_vals[order]

                vg_vals = group_velocity(k_vals, w_vals)
                print_gs7_dispersion_and_vg(b, k_vals, w_vals, c_vals, vg_vals, n_show=12)

            # explanatory note (important!)
            print("=== MMU GS#7 — NOTE ===")
            print("Because Kcell (on-site stiffness) is nonzero here, ω(k=0) is not expected to be 0.")
            print("If you set Kcell -> 0 (pure Laplacian), then an acoustic mode with ω(0)=0 must appear.")
            print()


if __name__ == "__main__":
    main()
