"""
MMU GS#8 — FIELD EQUATION (ring) + SYMBOL DISPERSION + LORENTZ KILL-TEST — GOLD STANDARD

Goal
- 1D nearest-neighbor *ring* lattice, N sites
- 3 DOF/site: (w2,w3,w4)
- Canonical stiffness scaling: K(a) = K0 / a^3 with a_vak = a0 + gamma_a*w4_0
- Two independent dispersion pipelines (must match):
    (A) Global generalized eigenmodes on ring: K u = ω^2 M u
    (B) Plane-wave / symbol method: det(K(k) - ω^2 M) = 0 with
        K(k) = Kcell + 2*Knn*(1 - cos(k))
- Robust mode->k mapping (rFFT power)
- Branch classification by polarization dominance
- GS checks:
    * symmetry + positive definiteness
    * M-orthonormality U^T M U ≈ I
    * eigen residuals
    * cross-validation: eigen ω(k) vs symbol ω(k)
    * Lorentz-style low-k fit per branch (gapped vs acoustic)
- Optional time-domain integration (Velocity-Verlet) as "field equation integrator"

Conventions
- lattice spacing a_latt = 1 (k is in rad/site)
- ring wave numbers: k_m = 2π m / N  (m=0..N-1), we report rFFT bins 0..N/2
- NN Laplacian per axis:
    K[n,n] += 2*Knn
    K[n,n±1] += -Knn
=> plane wave eigenvalue contribution: 2*Knn*(1 - cos k)

NOTE
- With nonzero on-site Kcell, ω(k=0) is generally > 0 (gapped).
- If you set Kcell -> 0, an acoustic ω(0)=0 mode must appear.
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
    Returns: lam (ascending), U (columns eigenvectors u), omega = sqrt(lam)
    Also normalizes columns such that U^T M U = I (numerically).
    """
    # Cholesky: M = L L^T
    L = np.linalg.cholesky(M)
    Linv = np.linalg.inv(L)

    # A = M^{-1/2} K M^{-1/2} = Linv * K * Linv^T
    A = sym(Linv @ K @ Linv.T)
    lam, Y = np.linalg.eigh(A)  # ascending
    lam = np.maximum(lam, 0.0)
    omega = np.sqrt(lam)

    # back-transform: u = M^{-1/2} y = Linv^T y
    U = Linv.T @ Y

    # enforce M-orthonormality by explicit normalization (tiny numeric polish)
    G = U.T @ (M @ U)
    d = np.sqrt(np.maximum(np.diag(G), 1e-30))
    U = U / d[None, :]

    return lam, U, omega


def mode_polarization(U: np.ndarray) -> np.ndarray:
    """
    Energy-proxy polarization fractions per mode, using sum(u_axis^2) over sites.
    Returns pol[m] = (p2,p3,p4).
    """
    nmode = U.shape[1]
    pol = np.zeros((nmode, 3), dtype=float)
    for m in range(nmode):
        u = U[:, m]
        u2 = u[0::3]
        u3 = u[1::3]
        u4 = u[2::3]
        e2 = float(np.sum(u2 * u2))
        e3 = float(np.sum(u3 * u3))
        e4 = float(np.sum(u4 * u4))
        et = e2 + e3 + e4 + 1e-30
        pol[m, :] = (e2 / et, e3 / et, e4 / et)
    return pol


def branch_label(pol_row: np.ndarray) -> str:
    return ("w2", "w3", "w4")[int(np.argmax(pol_row))]


def mode_k_map(U: np.ndarray, N: int, ignore_k0: bool = False):
    """
    Map each mode to dominant wave-number using rFFT power summed over components.
    Returns:
      mode_k (float): k in [0..pi]
      mode_k_idx (int): rFFT bin index
    """
    nmode = U.shape[1]
    ks_r = (2.0 * np.pi / N) * np.arange(N // 2 + 1)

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

        pwr = (np.abs(U2k) ** 2 + np.abs(U3k) ** 2 + np.abs(U4k) ** 2)
        if ignore_k0:
            pwr[0] = 0.0

        k_idx = int(np.argmax(pwr))
        mode_k_idx[m] = k_idx
        mode_k[m] = float(ks_r[k_idx])

    return mode_k, mode_k_idx


def vv_step(Minv, C, K, w, v, F, dt):
    """Velocity-Verlet step for: M wdd + C wd + K w = F."""
    a0 = Minv @ (F - C @ v - K @ w)
    w1 = w + v * dt + 0.5 * a0 * (dt * dt)
    a1 = Minv @ (F - C @ v - K @ w1)
    v1 = v + 0.5 * (a0 + a1) * dt
    return w1, v1


# ----------------------------- model build -----------------------------
def build_blocks_scaled(
    *,
    # base (unscaled) on-site stiffness (includes cross-couplings)
    k2=1.0, k3=1.3, k4=1.31, k23=0.0, k24=0.02, k34=0.03,
    # nearest-neighbor coupling (per axis; NN off-diags assumed zero)
    k_nn2=0.08, k_nn3=0.08, k_nn4=0.08,
    # geometry / prestress
    a0=1.0, gamma_a=0.02, w4_0=0.5,
):
    a_vak = a0 + gamma_a * w4_0
    if a_vak <= 0.0:
        raise ValueError("a_vak must be > 0 (check gamma_a, w4_0).")

    scale = 1.0 / (a_vak ** 3)

    Kcell0 = np.array(
        [[k2, k23, k24],
         [k23, k3, k34],
         [k24, k34, k4]],
        dtype=float
    )

    Knn0 = np.diag([k_nn2, k_nn3, k_nn4]).astype(float)

    Kcell = Kcell0 * scale
    Knn = Knn0 * scale

    return Kcell0, Knn0, Kcell, Knn, a_vak, scale


def build_global_matrices_ring(
    N: int,
    *,
    m_diag=(1.0, 1.0, 1.0),
    Kcell: np.ndarray,
    Knn: np.ndarray,
):
    """
    Build global M,K for a 1D ring of N sites, 3 DOF/site (w2,w3,w4).
    """
    dof = 3 * N
    M = np.zeros((dof, dof), dtype=float)
    K = np.zeros((dof, dof), dtype=float)

    m2, m3, m4 = m_diag

    for n in range(N):
        idx = slice(3 * n, 3 * n + 3)
        M[idx, idx] = np.diag([m2, m3, m4])

        # on-site + Laplacian diagonal
        K[idx, idx] += Kcell + 2.0 * Knn

        # neighbors (periodic)
        nL = (n - 1) % N
        nR = (n + 1) % N
        idxL = slice(3 * nL, 3 * nL + 3)
        idxR = slice(3 * nR, 3 * nR + 3)

        K[idx, idxL] += -Knn
        K[idx, idxR] += -Knn

    return sym(M), sym(K)


# ----------------------------- symbol dispersion -----------------------------
def symbol_K_of_k(Kcell: np.ndarray, Knn: np.ndarray, k: float) -> np.ndarray:
    """
    Plane-wave symbol for the ring operator:
      K(k) = Kcell + 2*Knn*(1 - cos k)
    """
    return sym(Kcell + 2.0 * Knn * (1.0 - np.cos(k)))


def symbol_omegas(Kk: np.ndarray, M0: np.ndarray) -> np.ndarray:
    """
    Solve det(Kk - ω^2 M0)=0 for 3x3 blocks by generalized eigen.
    Returns ω sorted ascending (3 values).
    """
    lam, _, omega = generalized_eigh(Kk, M0)
    return omega


# ----------------------------- reporting / checks -----------------------------
def eigen_checks(M: np.ndarray, K: np.ndarray, lam: np.ndarray, U: np.ndarray, n_show: int = 12):
    """
    Prints:
    - M-orthonormality error
    - eigen residuals for lowest n_show by λ
    """
    G = U.T @ (M @ U)
    I = np.eye(G.shape[0])
    dG = G - I
    max_err = float(np.max(np.abs(dG)))
    fro_err = float(np.linalg.norm(dG, ord="fro"))

    print("=== MMU GS#8 — EIGEN CHECKS ===")
    print("M-orthonormality (U^T M U ≈ I):")
    print(f"  max|G-I| = {max_err:.3e}   fro||G-I|| = {fro_err:.3e}")

    # residual: r = ||Ku - λMu|| / (||Ku|| + ||λMu||)
    idx = np.argsort(lam)
    print("Eigen residuals (lowest by λ): idx : rel_residual")
    for j in idx[: min(n_show, len(idx))]:
        u = U[:, j]
        Ku = K @ u
        Mu = M @ u
        num = np.linalg.norm(Ku - lam[j] * Mu)
        den = np.linalg.norm(Ku) + np.linalg.norm(lam[j] * Mu) + 1e-30
        print(f"  {int(j):4d} : {float(num/den):.3e}")
    print()


def print_matrix_sanity(
    N: int,
    a_vak: float,
    a0: float,
    gamma_a: float,
    w4_0: float,
    scale: float,
    Kcell0: np.ndarray,
    Knn0: np.ndarray,
    K: np.ndarray,
):
    print("=== MMU GS#8 — MATRIX SANITY ===")
    print(f"N={N}  a_vak={a_vak:.6f}  (a0={a0}, gamma_a={gamma_a}, w4_0={w4_0})")
    print(f"scale = 1/a_vak^3 = {scale:.9f}")
    print("Unscaled on-site Kcell0:\n", Kcell0)
    print("Unscaled NN Knn0:\n", Knn0)
    print("Scaled on-site K block (site 0):\n", K[0:3, 0:3])
    print(f"Scaled couplings: K[0,2] (w2-w4) = {float(K[0,2])}   K[1,2] (w3-w4) = {float(K[1,2])}")
    print()


def print_lowest_modes(omega: np.ndarray, mode_k: np.ndarray, pol: np.ndarray, n_low: int = 12, title: str = ""):
    idx_sort = np.argsort(omega)
    if title:
        print(title)
    print("lowest modes:  rank  idx   k       omega      pol(w2,w3,w4)  branch")
    for r in range(min(n_low, len(idx_sort))):
        i = int(idx_sort[r])
        p = pol[i]
        b = branch_label(p)
        print(f"{r:2d}:        {i:3d}  {mode_k[i]:.3f}  {omega[i]:.6f}   ({p[0]:.2f},{p[1]:.2f},{p[2]:.2f})   {b}")
    print()


def print_branch_tables(omega: np.ndarray, mode_k: np.ndarray, pol: np.ndarray, per_branch: int = 8, title: str = ""):
    if title:
        print(title)
    branches = {"w2": [], "w3": [], "w4": []}
    for i in range(len(omega)):
        branches[branch_label(pol[i])].append(i)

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


def bin_dispersion_by_k(mode_k: np.ndarray, omega: np.ndarray, pol: np.ndarray, branch: str, N: int):
    """
    Bin eigenmodes by rFFT k-bins and compute mean ω(k) for a given dominant branch.
    Returns arrays (k_bins, omega_mean, counts) for bins with counts>0.
    """
    ks = (2.0 * np.pi / N) * np.arange(N // 2 + 1)
    nb = ks.size
    wsum = np.zeros(nb, dtype=float)
    cnt = np.zeros(nb, dtype=int)

    # map each mode to nearest bin (it is already exactly a bin from mode_k_map)
    for i in range(len(omega)):
        if branch_label(pol[i]) != branch:
            continue
        # convert mode_k to bin index
        k_idx = int(np.round(mode_k[i] / (2.0 * np.pi / N)))
        k_idx = max(0, min(nb - 1, k_idx))
        wsum[k_idx] += float(omega[i])
        cnt[k_idx] += 1

    mask = cnt > 0
    return ks[mask], (wsum[mask] / cnt[mask]), cnt[mask]


def group_velocity_from_bins(k: np.ndarray, w: np.ndarray):
    """Centered finite-difference derivative dω/dk (same length, endpoints one-sided)."""
    vg = np.zeros_like(w)
    if len(w) == 1:
        return vg
    for i in range(len(w)):
        if i == 0:
            vg[i] = (w[i + 1] - w[i]) / (k[i + 1] - k[i])
        elif i == len(w) - 1:
            vg[i] = (w[i] - w[i - 1]) / (k[i] - k[i - 1])
        else:
            vg[i] = (w[i + 1] - w[i - 1]) / (k[i + 1] - k[i - 1])
    return vg


def print_dispersion_table(k: np.ndarray, w: np.ndarray, cnt: np.ndarray, branch: str, max_lines: int = 12):
    vg = group_velocity_from_bins(k, w)
    print(f"=== MMU GS#8 — DISPERSION + GROUP VELOCITY [{branch}] (from eigen bins) ===")
    print("  k        omega      v_g=dω/dk    count(modes mapped)")
    for i in range(min(max_lines, len(k))):
        print(f"  {k[i]:.3f}   {w[i]:.6f}    {vg[i]:.6f}     {int(cnt[i])}")
    if len(k) > max_lines:
        print(f"  ... ({len(k)-max_lines} more k-bins)")
    print()


def cross_validate_symbol_vs_eigen(
    *,
    N: int,
    M0: np.ndarray,
    Kcell: np.ndarray,
    Knn: np.ndarray,
    k_bins: np.ndarray,
    w_eig: np.ndarray,
    branch: str,
):
    """
    Compare eigen-binned ω(k) for a branch vs symbol ω_branch(k).
    For symbol: we compute 3 ωs at each k and assign them to branches by polarization of eigenvectors
    from the 3x3 generalized eigen (local).
    """
    # For the 3x3 problem at each k, we can classify the three modes by dominant component
    # using the eigenvectors of that 3x3 generalized eigensystem.
    w_sym = np.zeros_like(w_eig)

    for i, k in enumerate(k_bins):
        Kk = symbol_K_of_k(Kcell, Knn, float(k))
        lam_k, U_k, omega_k = generalized_eigh(Kk, M0)
        pol_k = mode_polarization(U_k)  # U_k is 3x3 so it works
        # pick the ω whose dominant branch matches
        # if multiple match (degenerate), take the smallest ω among those
        candidates = []
        for j in range(omega_k.size):
            if branch_label(pol_k[j]) == branch:
                candidates.append(float(omega_k[j]))
        if len(candidates) == 0:
            # fallback: choose closest ω to eigen value
            jbest = int(np.argmin(np.abs(omega_k - w_eig[i])))
            w_sym[i] = float(omega_k[jbest])
        else:
            w_sym[i] = float(min(candidates))

    # errors
    abs_err = np.abs(w_eig - w_sym)
    rel_err = abs_err / (np.abs(w_sym) + 1e-30)

    print(f"=== MMU GS#8 — CROSS-VALIDATION (symbol vs eigen bins) [{branch}] ===")
    print(f"  bins compared: {len(k_bins)}")
    print(f"  max abs error: {float(abs_err.max()):.3e}")
    print(f"  rms abs error: {float(np.sqrt(np.mean(abs_err**2))):.3e}")
    print(f"  max rel error: {float(rel_err.max()):.3e}")
    print(f"  rms rel error: {float(np.sqrt(np.mean(rel_err**2))):.3e}")
    print()


def low_k_fit_lorentz_style(k: np.ndarray, w: np.ndarray, *, a_latt: float = 1.0, kmax_frac: float = 0.25):
    """
    Low-k fit intended for "Lorentz kill-test" style diagnostics.

    If w is gapped: w(k) ~ w0 + A k^2  (leading correction)
      => A is reported, and an effective c_fit is defined as c_fit = sqrt(2*w0*A)
         (so that w ≈ w0 + (c^2/(2 w0)) k^2 )
    If w is acoustic: w(k) ~ c k (1 + beta (k a)^2)
      => fit w/k ~ c (1 + beta (k a)^2)

    We auto-detect "acoustic" if w0 is near 0 relative to w(kmax).
    Returns a dict with fit type and parameters + residual slope proxy.
    """
    if len(k) < 4:
        return {"type": "insufficient-data"}

    kmax = float(k.max())
    k_cut = kmax_frac * kmax
    mask = (k <= k_cut)
    kf = k[mask]
    wf = w[mask]

    if len(kf) < 4:
        return {"type": "insufficient-data"}

    w0 = float(wf[0])
    w_ref = float(wf[-1])
    acoustic = (abs(w0) < 1e-6) or (abs(w0) < 0.01 * abs(w_ref))

    if acoustic:
        # fit y = w/k = c*(1 + beta*(k a)^2) = c + c*beta*(k a)^2
        kk = kf[1:]  # skip k=0 to avoid division
        yy = (wf[1:] / kk)
        x = (kk * a_latt) ** 2
        A = np.vstack([np.ones_like(x), x]).T
        coeff, *_ = np.linalg.lstsq(A, yy, rcond=None)
        c = float(coeff[0])
        c_beta = float(coeff[1])
        beta = float(c_beta / (c + 1e-30))

        # residual slope vs x (a "kill" indicator if linear term appears)
        yhat = A @ coeff
        resid = yy - yhat
        # slope of resid vs x:
        slope = float(np.polyfit(x, resid, 1)[0])

        return {"type": "acoustic", "c_fit": c, "beta": beta, "resid_slope_vs_ka2": slope, "k_points": len(kk)}

    # gapped fit: w = w0 + A k^2
    x = (kf ** 2)
    A = np.vstack([np.ones_like(x), x]).T
    coeff, *_ = np.linalg.lstsq(A, wf, rcond=None)
    w0_fit = float(coeff[0])
    A2 = float(coeff[1])

    c_fit = float(np.sqrt(max(0.0, 2.0 * w0_fit * A2)))

    yhat = A @ coeff
    resid = wf - yhat
    slope = float(np.polyfit(x, resid, 1)[0])

    return {"type": "gapped", "w0_fit": w0_fit, "A_k2": A2, "c_fit": c_fit, "resid_slope_vs_k2": slope, "k_points": len(kf)}


def print_kill_test_report(branch: str, fitres: dict):
    print(f"=== MMU GS#8 — LORENTZ KILL-TEST (low-k fit) [{branch}] ===")
    if fitres.get("type") == "acoustic":
        print(f"fit: acoustic  ω≈c k (1+β(ka)^2)")
        print(f"  c_fit = {fitres['c_fit']:.6f}")
        print(f"  beta  = {fitres['beta']:.6e}")
        print(f"  resid_slope_vs_(ka)^2 = {fitres['resid_slope_vs_ka2']:.6e}")
        print(f"  k_points = {fitres['k_points']}")
    elif fitres.get("type") == "gapped":
        print(f"fit: gapped  ω≈ω0 + A k^2  (defines c via A=c^2/(2ω0))")
        print(f"  w0_fit = {fitres['w0_fit']:.6f}")
        print(f"  A_k2   = {fitres['A_k2']:.6e}")
        print(f"  c_fit  = {fitres['c_fit']:.6f}")
        print(f"  resid_slope_vs_k^2 = {fitres['resid_slope_vs_k2']:.6e}")
        print(f"  k_points = {fitres['k_points']}")
    else:
        print("fit: insufficient data")
    print()


# ----------------------------- main (GS#8) -----------------------------
def main():
    # ---------- config ----------
    N = 64

    # prestress background (static operating point; not integrated into linear delta model)
    w2_0 = 0.0
    w3_0 = 0.2
    w4_0 = 0.5

    # geometry coupling
    a0 = 1.0
    gamma_a = 0.02

    # stiffness params (single source of truth)
    K_PARAMS = dict(
        k2=1.0, k3=1.3, k4=1.31,
        k23=0.0, k24=0.02, k34=0.0,   # set as you like
        k_nn2=0.08, k_nn3=0.08, k_nn4=0.08
    )

    # masses
    m_diag = (1.0, 1.0, 1.0)
    M0 = np.diag(m_diag).astype(float)  # per-site mass block

    # damping (small uniform; ring has no sponge)
    damp = 0.002

    # toggles
    DO_EIGEN = True
    DO_SYMBOL = True
    DO_TIME = True

    # kill-test controls
    KMAX_FIT_FRAC = 0.25

    # ---------- build blocks + global matrices ----------
    Kcell0, Knn0, Kcell, Knn, a_vak, scale = build_blocks_scaled(
        a0=a0, gamma_a=gamma_a, w4_0=w4_0,
        **K_PARAMS
    )
    M, K = build_global_matrices_ring(N, m_diag=m_diag, Kcell=Kcell, Knn=Knn)
    C = np.eye(3 * N) * float(damp)

    # ---------- FAT tests (must-pass) ----------
    assert np.allclose(K, K.T, atol=1e-12), "K must be symmetric."
    assert np.allclose(M, M.T, atol=1e-12), "M must be symmetric."
    assert is_pos_def(M), "M must be positive definite."
    assert is_pos_def(K), "K must be positive definite (stability fail)."

    print_matrix_sanity(N, a_vak, a0, gamma_a, w4_0, scale, Kcell0, Knn0, K)

    # ---------- (A) global eigen dispersion on ring ----------
    if DO_EIGEN:
        lam, U, omega = generalized_eigh(K, M)
        pol = mode_polarization(U)
        mode_k, _ = mode_k_map(U, N, ignore_k0=False)

        print("=== MMU GS#8 — EIGEN DISPERSION (ring) ===")
        print_lowest_modes(omega, mode_k, pol, n_low=12, title="")
        print("=== MMU GS#8 — BRANCH-SEPARATED LOWEST MODES ===")
        print_branch_tables(omega, mode_k, pol, per_branch=8, title="")

        eigen_checks(M, K, lam, U, n_show=12)

        # dispersion tables per branch from eigen bins
        for b in ("w2", "w3", "w4"):
            kb, wb, cb = bin_dispersion_by_k(mode_k, omega, pol, b, N)
            print_dispersion_table(kb, wb, cb, b, max_lines=12)

        # kill-test low-k fit per branch
        for b in ("w2", "w3", "w4"):
            kb, wb, cb = bin_dispersion_by_k(mode_k, omega, pol, b, N)
            fitres = low_k_fit_lorentz_style(kb, wb, a_latt=1.0, kmax_frac=KMAX_FIT_FRAC)
            print_kill_test_report(b, fitres)

    # ---------- (B) symbol dispersion (plane wave) ----------
    if DO_SYMBOL and DO_EIGEN:
        # Use eigen-binned points as "comparison grid" (same bins, clean)
        for b in ("w2", "w3", "w4"):
            kb, wb, cb = bin_dispersion_by_k(mode_k, omega, pol, b, N)
            cross_validate_symbol_vs_eigen(
                N=N, M0=M0, Kcell=Kcell, Knn=Knn,
                k_bins=kb, w_eig=wb, branch=b
            )

    elif DO_SYMBOL and (not DO_EIGEN):
        # Standalone symbol report (no eigen cross-check)
        ks = (2.0 * np.pi / N) * np.arange(N // 2 + 1)
        print("=== MMU GS#8 — SYMBOL DISPERSION ONLY (no eigen run) ===")
        print("k     omega_sorted(3)")
        for k in ks[:12]:
            w3 = symbol_omegas(symbol_K_of_k(Kcell, Knn, float(k)), M0)
            print(f"{k:.3f}  {w3[0]:.6f}  {w3[1]:.6f}  {w3[2]:.6f}")
        print()

    # ---------- (C) time-domain "field equation integrator" ----------
    if DO_TIME:
        Minv = np.linalg.inv(M)

        dt = 0.02
        T = 800.0
        steps = int(T / dt)

        # state variables are DELTAS around prestress background
        w = np.zeros(3 * N, dtype=float)
        v = np.zeros(3 * N, dtype=float)

        # drive
        n_drive = 0
        drive_amp = 0.02
        drive_fHz = 0.06
        drive_w = 2.0 * np.pi * drive_fHz

        def force_vec(t: float) -> np.ndarray:
            F = np.zeros(3 * N, dtype=float)
            f2 = drive_amp * np.sin(drive_w * t)
            F[3 * n_drive:3 * n_drive + 3] = np.array([f2, 0.0, 0.0], dtype=float)
            return F

        # readout at opposite site
        n_out = (N // 2) % N
        out = np.zeros((steps, 3), dtype=float)
        E = np.zeros(steps, dtype=float)

        for i in range(steps):
            t = i * dt
            F = force_vec(t)
            w, v = vv_step(Minv, C, K, w, v, F, dt)

            out[i, :] = w[3 * n_out:3 * n_out + 3]
            E[i] = 0.5 * (v @ (M @ v)) + 0.5 * (w @ (K @ w))

        win = slice(int(0.7 * steps), steps)
        rms_out = np.sqrt(np.mean(out[win, :] ** 2, axis=0))

        print("=== MMU GS#8 — FIELD EQUATION TIME DOMAIN (ring) ===")
        print(f"N={N}  dt={dt}  T={T}  steps={steps}")
        print(f"Prestress (not integrated): w2_0={w2_0}  w3_0={w3_0}  w4_0={w4_0}")
        print(f"Geometry: a_vak = a0 + gamma_a*w4_0 = {a_vak:.6f}  (a0={a0}, gamma_a={gamma_a})")
        print(f"Drive: amp={drive_amp}  fHz={drive_fHz}  site={n_drive}  axis=w2")
        print(f"Readout site: {n_out} (opposite)")
        print("Readout RMS (w2,w3,w4):", rms_out)
        print("Energy stats (min,max):", float(E.min()), float(E.max()))
        print()

    print("=== MMU GS#8 — NOTE ===")
    print("Because Kcell (on-site stiffness) is nonzero here, ω(k=0) is not expected to be 0.")
    print("If you set Kcell -> 0 (pure Laplacian), then an acoustic mode with ω(0)=0 must appear.")
    print()


if __name__ == "__main__":
    main()
