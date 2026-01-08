"""
MMU GS#9 — ACOUSTIC LORENTZ KILL-TEST + BRANCH MIXING + SYMBOL↔GLOBAL EIGENVECTOR AUDIT
(ring lattice, periodic BC) — GOLD STANDARD

What GS#9 adds (on top of GS#8)
1) Acoustic-limit option:
   - If Kcell = 0 (pure NN Laplacian), an acoustic mode MUST appear with ω(k=0)=0.
   - We run a dedicated Lorentz-style low-k test: ω ≈ c k (not gapped).

2) Branch mixing:
   - Turn on k34 (and/or k24,k23) and verify polarization mixing behaves as expected.

3) Symbolic vs global cross-validation (strong form):
   - Not only ω(k) agreement, but also eigenvector agreement (up to sign/phase).
   - For each k-bin we compare the 3×3 symbolic eigenvectors against the
     global-ring modes mapped to the same k via rFFT power.

Gold-standard invariants (must-pass)
- M,K symmetric
- M positive definite
- K positive semidefinite in acoustic limit; positive definite in gapped case
- Generalized eigen solve via symmetric transform
- Deterministic prints (no duplicates)

GS#9.1 PATCH (critical fix)
- Robust residual checks for semidefinite K:
  relative residuals for λ>0
  absolute “null-mode” residuals for λ≈0 (otherwise rel-residual is ill-defined)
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


def is_pos_semidef(A: np.ndarray, tol: float = 1e-12) -> bool:
    w = np.linalg.eigvalsh(sym(A))
    return bool(np.min(w) >= -tol)


def generalized_eigh(K: np.ndarray, M: np.ndarray):
    """
    Solve K u = λ M u with K,M symmetric and M positive definite.
    Returns:
      lam (ascending, clipped to >=0),
      U   (columns eigenvectors u),
      omega = sqrt(lam),
      G = U^T M U   (orthonormality audit)
    """
    M = sym(M)
    K = sym(K)

    L = np.linalg.cholesky(M)        # M = L L^T
    Linv = np.linalg.inv(L)
    A = Linv @ K @ Linv.T            # A = M^{-1/2} K M^{-1/2}
    A = sym(A)

    lam, Y = np.linalg.eigh(A)       # lam ascending
    lam = np.maximum(lam, 0.0)
    omega = np.sqrt(lam)

    U = Linv.T @ Y                   # u = M^{-1/2} y
    G = U.T @ M @ U
    return lam, U, omega, G


def mode_polarization(U: np.ndarray) -> np.ndarray:
    """
    Energy-proxy polarization fractions per mode: sum(u_axis^2) over sites.
    Returns pol[m] = (p2,p3,p4).
    """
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
    Map each global mode to dominant ring wave-number using rFFT power on each component.
    mode_k_idx in rFFT bins: 0..N/2
    """
    nmode = U.shape[1]
    ks_r = (2.0*np.pi/N) * np.arange(N//2 + 1)   # rFFT bins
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

    return mode_k, mode_k_idx


# ----------------------------- GS#9.1 PATCH — semidefinite-safe eigen residuals -----------------------------
def eigen_residuals_semidef_safe(
    K: np.ndarray,
    M: np.ndarray,
    lam: np.ndarray,
    U: np.ndarray,
    idx_list=None,
    lam_zero_tol: float = 1e-12,
    abs_tol: float = 1e-12,
):
    """
    Robust residuals for generalized eigenpairs K u = λ M u.

    For λ > lam_zero_tol:
      rel_res = ||K u - λ M u|| / (||K u|| + |λ| ||M u|| + eps)

    For λ <= lam_zero_tol (null/near-null modes, acoustic k=0):
      abs_res = ||K u|| / (||K||_F * ||u|| + eps)
      null_ok = abs_res < abs_tol
    """
    if idx_list is None:
        idx_list = list(range(min(12, U.shape[1])))

    K_normF = float(np.linalg.norm(K, ord="fro"))
    eps = 1e-30
    out = []

    for i in idx_list:
        i = int(i)
        u = U[:, i]
        Ku = K @ u
        Mu = M @ u
        li = float(lam[i])

        r = Ku - li * Mu
        r_norm = float(np.linalg.norm(r))
        Ku_norm = float(np.linalg.norm(Ku))
        Mu_norm = float(np.linalg.norm(Mu))
        u_norm  = float(np.linalg.norm(u))

        if li <= lam_zero_tol:
            abs_res = r_norm / (K_normF * u_norm + eps)
            out.append(
                dict(
                    idx=i,
                    lam=li,
                    is_null=True,
                    abs_res=abs_res,
                    null_ok=bool(abs_res < abs_tol),
                    rel_res=None,
                )
            )
        else:
            rel_res = r_norm / (Ku_norm + abs(li) * Mu_norm + eps)
            out.append(
                dict(
                    idx=i,
                    lam=li,
                    is_null=False,
                    abs_res=None,
                    null_ok=None,
                    rel_res=rel_res,
                )
            )
    return out


def print_eigen_checks_semidef_safe(
    M: np.ndarray,
    K: np.ndarray,
    lam: np.ndarray,
    U: np.ndarray,
    G: np.ndarray,
    n_check: int = 12,
    lam_zero_tol: float = 1e-12,
    abs_tol: float = 1e-12,
):
    """
    GS#9.1 replacement for the eigen-check block.
    """
    print("=== MMU GS#9 — EIGEN CHECKS (semidefinite-safe) ===")

    I = np.eye(G.shape[0])
    DIFF = G - I
    max_err = float(np.max(np.abs(DIFF)))
    fro_err = float(np.linalg.norm(DIFF, ord="fro"))
    print("M-orthonormality (U^T M U ≈ I):")
    print(f"  max|G-I| = {max_err:.3e}   fro||G-I|| = {fro_err:.3e}")

    idx_sorted = np.argsort(lam)
    idx_list = [int(i) for i in idx_sorted[:min(n_check, len(idx_sorted))]]

    res = eigen_residuals_semidef_safe(
        K=K, M=M, lam=lam, U=U,
        idx_list=idx_list,
        lam_zero_tol=lam_zero_tol,
        abs_tol=abs_tol,
    )

    print("Eigen residuals (lowest by λ): idx : λ : residual")
    for d in res:
        if d["is_null"]:
            tag = "NULLMODE_OK" if d["null_ok"] else "NULLMODE_WARN"
            print(f"  {d['idx']:4d} : {d['lam']:.3e} : abs_res={d['abs_res']:.3e}  [{tag}]")
        else:
            print(f"  {d['idx']:4d} : {d['lam']:.6e} : rel_res={d['rel_res']:.3e}")
    print()


# ----------------------------- model build -----------------------------
def build_global_matrices_ring(
    N: int,
    m_diag=(1.0, 1.0, 1.0),
    # base (unscaled) on-site stiffness (includes cross-couplings)
    k2=1.0, k3=1.3, k4=1.31, k23=0.0, k24=0.02, k34=0.03,
    # nearest-neighbor coupling (per axis; NN off-diags assumed zero)
    k_nn2=0.08, k_nn3=0.08, k_nn4=0.08,
    # geometry / prestress scaling
    a0=1.0, gamma_a=0.02, w4_0=0.5,
    # acoustic option:
    acoustic_limit: bool = False,
):
    """
    1D ring, N sites, 3 DOF/site (w2,w3,w4).

    K = (Kcell + Laplacian(Knn)) * scale, scale=1/a_vak^3.
    Laplacian per axis:
      K[n,n] += 2*Knn
      K[n,n±1] += -Knn

    If acoustic_limit=True:
      Kcell := 0  (pure Laplacian -> acoustic modes ω(0)=0 must exist).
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
    if acoustic_limit:
        Kcell0 = np.zeros((3, 3), dtype=float)

    Knn0 = np.diag([k_nn2, k_nn3, k_nn4]).astype(float)

    Kcell = Kcell0 * scale
    Knn  = Knn0  * scale

    M = np.zeros((dof, dof), dtype=float)
    K = np.zeros((dof, dof), dtype=float)

    m2, m3, m4 = m_diag
    for n in range(N):
        idx = slice(3*n, 3*n+3)
        M[idx, idx] = np.diag([m2, m3, m4])

        K[idx, idx] += Kcell + 2.0 * Knn

        nL = (n - 1) % N
        nR = (n + 1) % N
        idxL = slice(3*nL, 3*nL+3)
        idxR = slice(3*nR, 3*nR+3)
        K[idx, idxL] += -Knn
        K[idx, idxR] += -Knn

    return sym(M), sym(K), a_vak, scale, Kcell0, Knn0


# ----------------------------- symbolic dispersion -----------------------------
def symbol_dynamical_matrix(k: float, Kcell0: np.ndarray, Knn0: np.ndarray, scale: float) -> np.ndarray:
    """
    3×3 symbolic stiffness in k-space for ring NN Laplacian:
      D(k) = (Kcell0 + 2(1-cos k) Knn0) * scale
    """
    fac = 2.0 * (1.0 - np.cos(k))
    D0 = Kcell0 + fac * Knn0
    return sym(D0 * scale)


def symbol_generalized_eigs(k: float, Kcell0: np.ndarray, Knn0: np.ndarray, scale: float, m_diag=(1, 1, 1)):
    """
    Solve D(k) v = ω^2 M0 v, where M0 = diag(m2,m3,m4).
    Returns ω (ascending) and V (columns are eigenvectors in component space).
    """
    M0 = np.diag(m_diag).astype(float)
    Dk = symbol_dynamical_matrix(k, Kcell0, Knn0, scale)
    lam, V, omg, _G = generalized_eigh(Dk, M0)
    return omg, V


# ----------------------------- reports -----------------------------
def print_matrix_sanity(N, a_vak, a0, gamma_a, w4_0, scale, Kcell0, Knn0, K):
    print("=== MMU GS#9 — MATRIX SANITY ===")
    print(f"N={N}  a_vak={a_vak:.6f}  (a0={a0}, gamma_a={gamma_a}, w4_0={w4_0})")
    print(f"scale = 1/a_vak^3 = {scale:.9f}")
    print("Unscaled on-site Kcell0:\n", Kcell0)
    print("Unscaled NN Knn0:\n", Knn0)
    print("Scaled on-site K block (site 0):\n", K[0:3, 0:3])
    print("Scaled couplings: K[0,2] (w2-w4) =", float(K[0, 2]), "  K[1,2] (w3-w4) =", float(K[1, 2]))
    print()


def print_lowest_modes(omega, mode_k, pol, n_low=12):
    idx_sort = np.argsort(omega)
    print("=== MMU GS#9 — EIGEN DISPERSION (ring) ===")
    print("lowest modes:  rank  idx   k       omega      pol(w2,w3,w4)  branch")
    for r in range(min(n_low, len(idx_sort))):
        i = int(idx_sort[r])
        p = pol[i]
        b = branch_label(p)
        print(f"{r:2d}:        {i:3d}  {mode_k[i]:.3f}  {omega[i]:.6f}   ({p[0]:.2f},{p[1]:.2f},{p[2]:.2f})   {b}")
    print()


def print_branch_tables(omega, mode_k, pol, per_branch=8):
    branches = {"w2": [], "w3": [], "w4": []}
    for i in range(len(omega)):
        branches[branch_label(pol[i])].append(i)

    print("=== MMU GS#9 — BRANCH-SEPARATED LOWEST MODES ===")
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


def acoustic_or_gapped_kill_test(k_vals, w_vals, acoustic: bool):
    """
    Low-k fit:
    - acoustic:  ω ≈ c k + B k^3   (report c, B, residual slope vs k^3)
    - gapped:    ω ≈ ω0 + A k^2    (and c via A=c^2/(2ω0))
    """
    k = np.array(k_vals, dtype=float)
    w = np.array(w_vals, dtype=float)

    if acoustic:
        X = np.vstack([k, k**3]).T
        beta, *_ = np.linalg.lstsq(X, w, rcond=None)
        c_fit = float(beta[0])
        B_fit = float(beta[1])
        w_fit = X @ beta
        resid = w - w_fit
        x = k**3
        slope = float(np.polyfit(x, resid, 1)[0]) if len(x) >= 2 else 0.0
        return dict(model="acoustic ω≈c k + B k^3", c_fit=c_fit, B_fit=B_fit,
                    resid_slope_vs_k3=slope, rms=float(np.sqrt(np.mean(resid**2))))
    else:
        X = np.vstack([np.ones_like(k), k**2]).T
        beta, *_ = np.linalg.lstsq(X, w, rcond=None)
        w0 = float(beta[0])
        A  = float(beta[1])
        c  = float(np.sqrt(max(0.0, 2.0*w0*A)))
        w_fit = X @ beta
        resid = w - w_fit
        x = k**2
        slope = float(np.polyfit(x, resid, 1)[0]) if len(x) >= 2 else 0.0
        return dict(model="gapped ω≈ω0 + A k^2", w0_fit=w0, A_k2=A, c_fit=c,
                    resid_slope_vs_k2=slope, rms=float(np.sqrt(np.mean(resid**2))))


def collect_branch_bins(omega, mode_k_idx, pol, branch: str, N: int):
    bins: dict[int, list[int]] = {}
    for i in range(len(omega)):
        if branch_label(pol[i]) != branch:
            continue
        ki = int(mode_k_idx[i])
        bins.setdefault(ki, []).append(int(i))
    for ki in bins:
        bins[ki] = sorted(bins[ki], key=lambda j: omega[j])
    return bins


def dispersion_tables_from_bins(omega, mode_k_idx, pol, branch: str, N: int):
    ks_r = (2.0*np.pi/N) * np.arange(N//2 + 1)
    bins = collect_branch_bins(omega, mode_k_idx, pol, branch, N)

    k_list, w_list, c_list = [], [], []
    for ki in range(len(ks_r)):
        if ki not in bins:
            continue
        idx = bins[ki]
        k_list.append(float(ks_r[ki]))
        w_list.append(float(omega[idx[0]]))   # lowest ω in that bin for that branch
        c_list.append(len(idx))
    return k_list, w_list, c_list


def print_dispersion_and_group_velocity(branch: str, k_list, w_list, c_list):
    print(f"=== MMU GS#9 — DISPERSION + GROUP VELOCITY [{branch}] (from eigen bins) ===")
    print("  k        omega      v_g=dω/dk    count(modes mapped)")
    if len(k_list) < 3:
        print("  (not enough bins)")
        print()
        return

    k = np.array(k_list, dtype=float)
    w = np.array(w_list, dtype=float)
    vg = np.gradient(w, k)

    for i in range(min(12, len(k))):
        print(f"  {k[i]:5.3f}   {w[i]:8.6f}   {vg[i]:9.6f}     {c_list[i]}")
    if len(k) > 12:
        print(f"  ... ({len(k)-12} more k-bins)")
    print()


def run_low_k_kill(branch: str, acoustic: bool, k_list, w_list, k_points=9):
    k = np.array(k_list, dtype=float)
    w = np.array(w_list, dtype=float)
    if acoustic:
        mask = k > 0
        k = k[mask]
        w = w[mask]
    n = min(k_points, len(k))
    k = k[:n]
    w = w[:n]

    out = acoustic_or_gapped_kill_test(k, w, acoustic=acoustic)

    print(f"=== MMU GS#9 — LORENTZ KILL-TEST (low-k fit) [{branch}] ===")
    print("fit:", out["model"])
    if acoustic:
        print(f"  c_fit  = {out['c_fit']:.6f}")
        print(f"  B_fit  = {out['B_fit']:.6e}")
        print(f"  resid_slope_vs_k^3 = {out['resid_slope_vs_k3']:.6e}")
        print(f"  rms_residual = {out['rms']:.3e}")
    else:
        print(f"  w0_fit = {out['w0_fit']:.6f}")
        print(f"  A_k2   = {out['A_k2']:.6e}")
        print(f"  c_fit  = {out['c_fit']:.6f}")
        print(f"  resid_slope_vs_k^2 = {out['resid_slope_vs_k2']:.6e}")
        print(f"  rms_residual = {out['rms']:.3e}")
    print(f"  k_points = {n}")
    print()


def symbolic_vs_global_audit(omega, U, mode_k_idx, Kcell0, Knn0, scale, m_diag, N, k_bins_max=None):
    """
    Strong audit:
    - ω_sym(k) vs ω_global(mapped)
    - eigenvector alignment in component space (mixing-direction audit)

    Global mode (3N) -> 3-vector via RMS per component across sites:
      g = [||u2||, ||u3||, ||u4||], normalized.
    """
    ks_r = (2.0*np.pi/N) * np.arange(N//2 + 1)
    n_bins = len(ks_r) if k_bins_max is None else min(len(ks_r), int(k_bins_max))

    print("=== MMU GS#9 — SYMBOL↔GLOBAL AUDIT (ω + mixing vectors) ===")
    print("k_idx  k     ω_sym(3)                 ω_global(mapped)          best |dot| per sym vec")

    for ki in range(n_bins):
        k = float(ks_r[ki])
        omg_s, V_s = symbol_generalized_eigs(k, Kcell0, Knn0, scale, m_diag=m_diag)

        idx_g = np.where(mode_k_idx == ki)[0]
        idx_g = idx_g[np.argsort(omega[idx_g])]

        mix_g = []
        omg_g = []
        for j in idx_g:
            u = U[:, int(j)]
            a2 = np.linalg.norm(u[0::3])
            a3 = np.linalg.norm(u[1::3])
            a4 = np.linalg.norm(u[2::3])
            v = np.array([a2, a3, a4], dtype=float)
            v = v / (np.linalg.norm(v) + 1e-30)
            mix_g.append(v)
            omg_g.append(float(omega[int(j)]))

        aligns = []
        for s in range(3):
            vs = V_s[:, s].copy()
            vs = vs / (np.linalg.norm(vs) + 1e-30)
            best = 0.0
            for vg in mix_g:
                best = max(best, float(abs(np.dot(vs, vg))))
            aligns.append(best)

        w_s = f"({omg_s[0]:.6f},{omg_s[1]:.6f},{omg_s[2]:.6f})"
        if len(omg_g) == 0:
            w_g = "[]"
        else:
            w_g = "[" + ",".join(f"{x:.6f}" for x in omg_g[:3]) + (",..." if len(omg_g) > 3 else "") + "]"
        print(f"{ki:4d}  {k:5.3f}  {w_s:26s}  {w_g:24s}  ({aligns[0]:.2f},{aligns[1]:.2f},{aligns[2]:.2f})")

    print()


# ----------------------------- main (GS#9) -----------------------------
def main():
    # ---------- config ----------
    N = 64
    a0 = 1.0
    gamma_a = 0.02
    w4_0 = 0.5
    m_diag = (1.0, 1.0, 1.0)

    # Acoustic Lorentz test (Kcell0 forced to 0)
    acoustic_limit = True   # True => ω(0)=0 required

    # stiffness params (single source of truth)
    # NOTE: if acoustic_limit=True, these Kcell values are ignored (Kcell->0 by design).
    K_PARAMS = dict(
        k2=1.0, k3=1.3, k4=1.31,
        k23=0.00, k24=0.02, k34=0.20,   # mixing knobs (effective only if acoustic_limit=False)
        k_nn2=0.08, k_nn3=0.08, k_nn4=0.08
    )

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
        assert is_pos_semidef(K, tol=1e-12), "K must be positive SEMI-definite in acoustic limit."
    else:
        assert is_pos_def(K), "K must be positive definite (stability fail)."

    print_matrix_sanity(N, a_vak, a0, gamma_a, w4_0, scale, Kcell0, Knn0, K)

    # ---------- eigen solve ----------
    lam, U, omega, G = generalized_eigh(K, M)
    pol = mode_polarization(U)
    mode_k, mode_k_idx = mode_k_map(U, N, ignore_k0=False)

    print_lowest_modes(omega, mode_k, pol, n_low=12)
    print_branch_tables(omega, mode_k, pol, per_branch=8)

    # ---------- GS#9.1 PATCH applied HERE ----------
    # fixes the misleading "rel_residual ~ 1" for λ=0 acoustic modes
    print_eigen_checks_semidef_safe(
        M=M, K=K, lam=lam, U=U, G=G,
        n_check=12,
        lam_zero_tol=1e-12,
        abs_tol=1e-12,
    )

    # ---------- dispersion tables + group velocity + kill tests ----------
    for b in ("w2", "w3", "w4"):
        k_list, w_list, c_list = dispersion_tables_from_bins(omega, mode_k_idx, pol, b, N)
        print_dispersion_and_group_velocity(b, k_list, w_list, c_list)
        run_low_k_kill(b, acoustic=acoustic_limit, k_list=k_list, w_list=w_list, k_points=9)

    # ---------- symbol ↔ global audit (ω + mixing vectors) ----------
    symbolic_vs_global_audit(
        omega=omega, U=U, mode_k_idx=mode_k_idx,
        Kcell0=Kcell0, Knn0=Knn0, scale=scale,
        m_diag=m_diag, N=N, k_bins_max=16
    )

    # ---------- explicit note ----------
    print("=== MMU GS#9 — NOTE ===")
    if acoustic_limit:
        print("acoustic_limit=True => Kcell0=0 by design. Therefore acoustic modes with ω(k=0)=0 are REQUIRED.")
        print("Eigen residuals for λ≈0 are checked via abs_res (null-mode check), not relative residual.")
        print("If you switch acoustic_limit=False, ω(0) becomes gapped and the low-k fit must use ω≈ω0 + A k^2.")
    else:
        print("acoustic_limit=False => gapped branches are expected because Kcell0 ≠ 0.")
    print()


if __name__ == "__main__":
    main()
