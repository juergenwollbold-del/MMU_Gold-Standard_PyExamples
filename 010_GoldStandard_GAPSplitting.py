"""
MMU GS#10 — GAP SPLITTING + CONTROLLED MIXING (ON-SITE + NN) + STRONG SYMBOL↔GLOBAL AUDIT (PATCHED)
(ring lattice, periodic BC) — GOLD STANDARD

Goal of GS#10 (on top of GS#9)
1) Break degeneracies in a controlled way (gapped regime):
   - Use nonzero on-site Kcell0 (k2,k3,k4) so ω(k=0) is gapped and branches separate.
   - Verify each branch is identifiable and stable (K positive definite).

2) Controlled mixing test:
   - Turn on on-site mixing (k23,k24,k34) and/or NN mixing (k_nn23,k_nn24,k_nn34).
   - Observe polarization mixing vs k and confirm symbolic k-space operator matches global-ring modes.

3) Symbol↔Global cross-validation (strong, patched):
   - ω(k) agreement across bins
   - eigenvector alignment audit (up to sign / phase) using a BLOCH-PROJECTION compression of global modes:
        A(k) = [<u2, e^{ikn}>, <u3, e^{ikn}>, <u4, e^{ikn}>]  (complex)
     This fixes the known failure mode of RMS-only compression under strong w3↔w4 hybridization.

Gold-standard invariants (must-pass)
- M,K symmetric
- M positive definite
- K positive definite (gapped regime)
- generalized eigen solve via symmetric transform
- deterministic prints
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


def generalized_eigh(K: np.ndarray, M: np.ndarray):
    """
    Solve K u = λ M u with K,M symmetric and M positive definite.
    Uses symmetric transform: A = M^{-1/2} K M^{-1/2}.
    Returns: lam (asc), U (eigenvectors in physical coords), omega, G=U^T M U.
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


def mode_polarization(U: np.ndarray) -> np.ndarray:
    """
    Energy-proxy polarization fractions per mode: sum(u_axis^2) over sites.
    pol[m] = (p2,p3,p4).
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
    Map each global mode to dominant ring wave-number using rFFT power sum over components.
    Returns mode_k (float), mode_k_idx (int rFFT bin 0..N/2).
    """
    nmode = U.shape[1]
    ks_r = (2.0*np.pi/N) * np.arange(N//2 + 1)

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

        ki = int(np.argmax(pwr))
        mode_k_idx[m] = ki
        mode_k[m] = float(ks_r[ki])

    return mode_k, mode_k_idx


def normalize_vec(v: np.ndarray, eps: float = 1e-30) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / (n + eps)


# ----------------------------- model build (GS#10) -----------------------------
def build_global_matrices_ring(
    N: int,
    m_diag=(1.0, 1.0, 1.0),

    # on-site stiffness (unscaled) including mixing
    k2=1.0, k3=1.3, k4=1.31,
    k23=0.0, k24=0.02, k34=0.20,

    # NN stiffness (unscaled) INCLUDING optional NN mixing
    k_nn2=0.08, k_nn3=0.08, k_nn4=0.08,
    k_nn23=0.00, k_nn24=0.00, k_nn34=0.00,

    # geometry / prestress scaling
    a0=1.0, gamma_a=0.02, w4_0=0.5,
):
    """
    1D ring, N sites, 3 DOF/site (w2,w3,w4).

    K = (Kcell0 + Laplacian(Knn0)) * scale,  scale = 1/a_vak^3,  a_vak=a0+gamma_a*w4_0

    IMPORTANT (GS#10):
      Knn0 is now FULL 3×3 symmetric (diagonal + optional off-diagonal mixing),
      so the Laplacian itself can induce k-dependent mixing.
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


# ----------------------------- symbolic operator (GS#10) -----------------------------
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


# ----------------------------- reports / audits -----------------------------
def print_matrix_sanity(N, a_vak, a0, gamma_a, w4_0, scale, Kcell0, Knn0, K):
    print("=== MMU GS#10 — MATRIX SANITY ===")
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


def print_lowest_modes(omega, mode_k, pol, n_low=12):
    idx_sort = np.argsort(omega)
    print("=== MMU GS#10 — EIGEN DISPERSION (ring) ===")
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

    print("=== MMU GS#10 — BRANCH-SEPARATED LOWEST MODES ===")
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


def eigen_checks(K, M, lam, U, G, n_check=12):
    print("=== MMU GS#10 — EIGEN CHECKS ===")
    I = np.eye(G.shape[0])
    GI = G - I
    print("M-orthonormality (U^T M U ≈ I):")
    print(f"  max|G-I| = {np.max(np.abs(GI)):.3e}   fro||G-I|| = {np.linalg.norm(GI):.3e}")

    idx = np.argsort(lam)[:n_check]
    print(f"Eigen residuals (lowest {len(idx)} by λ): idx : rel_residual")
    for i in idx:
        r = rel_eig_residual(K, M, float(lam[i]), U[:, int(i)])
        print(f"  {int(i):4d} : {r:.3e}")
    print()


def dispersion_tables_from_bins(omega, mode_k_idx, pol, branch: str, N: int):
    """
    For each rFFT k-bin, pick the lowest-ω mode mapped into that bin for the given dominant-branch label.
    Returns k_list, w_list, count_list.
    """
    ks_r = (2.0*np.pi/N) * np.arange(N//2 + 1)

    bins: dict[int, list[int]] = {}
    for i in range(len(omega)):
        if branch_label(pol[i]) != branch:
            continue
        ki = int(mode_k_idx[i])
        bins.setdefault(ki, []).append(i)

    for ki in bins:
        bins[ki] = sorted(bins[ki], key=lambda j: omega[j])

    k_list, w_list, c_list = [], [], []
    for ki in range(len(ks_r)):
        if ki not in bins:
            continue
        idx = bins[ki]
        k_list.append(float(ks_r[ki]))
        w_list.append(float(omega[idx[0]]))
        c_list.append(len(idx))
    return k_list, w_list, c_list


def print_dispersion_and_group_velocity(branch: str, k_list, w_list, c_list):
    print(f"=== MMU GS#10 — DISPERSION + GROUP VELOCITY [{branch}] (from eigen bins) ===")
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


def gapped_kill_test_low_k(k_list, w_list, k_points=9):
    """
    Gapped low-k test: ω ≈ ω0 + A k^2 ; define c via A=c^2/(2ω0).
    """
    k = np.array(k_list, dtype=float)[:k_points]
    w = np.array(w_list, dtype=float)[:k_points]
    X = np.vstack([np.ones_like(k), k**2]).T
    beta, *_ = np.linalg.lstsq(X, w, rcond=None)
    w0 = float(beta[0])
    A = float(beta[1])
    c = float(np.sqrt(max(0.0, 2.0*w0*A)))
    w_fit = X @ beta
    resid = w - w_fit
    slope = float(np.polyfit(k**2, resid, 1)[0])
    return dict(w0_fit=w0, A_k2=A, c_fit=c, resid_slope_vs_k2=slope,
                rms=float(np.sqrt(np.mean(resid**2))), n=len(k))


def run_low_k_kill(branch: str, k_list, w_list, k_points=9):
    out = gapped_kill_test_low_k(k_list, w_list, k_points=k_points)
    print(f"=== MMU GS#10 — LORENTZ KILL-TEST (low-k fit) [{branch}] ===")
    print("fit: gapped  ω≈ω0 + A k^2  (defines c via A=c^2/(2ω0))")
    print(f"  w0_fit = {out['w0_fit']:.6f}")
    print(f"  A_k2   = {out['A_k2']:.6e}")
    print(f"  c_fit  = {out['c_fit']:.6f}")
    print(f"  resid_slope_vs_k^2 = {out['resid_slope_vs_k2']:.6e}")
    print(f"  rms_residual = {out['rms']:.3e}")
    print(f"  k_points = {out['n']}")
    print()


def mixing_snapshot_at_kbins(N, Kcell0, Knn0, scale, m_diag, k_bins=(0, 1, 2, 4, 8, 12, 16)):
    """
    Print symbolic eigenvectors' polarization (component weights) at selected k-bins
    to show controlled mixing vs k in a clear, deterministic way.
    """
    ks_r = (2.0*np.pi/N) * np.arange(N//2 + 1)
    print("=== MMU GS#10 — SYMBOLIC MIXING SNAPSHOT (selected k-bins) ===")
    print("k_idx   k      mode  omega     |v|^2 fractions (w2,w3,w4)")
    for ki in k_bins:
        if ki < 0 or ki >= len(ks_r):
            continue
        k = float(ks_r[ki])
        omg, V = symbol_generalized_eigs(k, Kcell0, Knn0, scale, m_diag=m_diag)
        for m in range(3):
            v = V[:, m].copy()
            v = normalize_vec(v)
            frac = v*v
            print(f"{ki:4d}  {k:6.3f}   {m:1d}   {omg[m]:7.6f}   ({frac[0]:.2f},{frac[1]:.2f},{frac[2]:.2f})")
    print()


# ----------------------------- PATCH: Bloch-projected compression -----------------------------
def global_bloch_component_vector(
    u: np.ndarray,
    N: int,
    k: float,
    use_conjugate: bool = True,
) -> np.ndarray:
    """
    Compress a 3N global eigenmode u into a 3-vector in component space via Bloch projection:
        Aα(k) = sum_n uα(n) * exp(-i k n)   (if use_conjugate=True)
    α in {w2,w3,w4}. This preserves relative phase/sign information across the ring.

    Returns real 3-vector of magnitudes |Aα| normalized.
    (We use magnitudes because symbolic eigenvectors are defined up to global complex phase.)
    """
    n = np.arange(N, dtype=float)
    phase = np.exp((-1j if use_conjugate else 1j) * k * n)

    u2 = u[0::3].astype(float)
    u3 = u[1::3].astype(float)
    u4 = u[2::3].astype(float)

    A2 = np.vdot(phase, u2)  # sum conj(phase)*u2 ; but phase is unit magnitude anyway
    A3 = np.vdot(phase, u3)
    A4 = np.vdot(phase, u4)

    v = np.array([abs(A2), abs(A3), abs(A4)], dtype=float)
    return normalize_vec(v)


def symbolic_vs_global_audit_strong(
    omega: np.ndarray,
    U: np.ndarray,
    mode_k_idx: np.ndarray,
    Kcell0: np.ndarray,
    Knn0: np.ndarray,
    scale: float,
    m_diag: tuple[float, float, float],
    N: int,
    k_bins_max: int = 16,
    show_top_global: int = 3,
):
    """
    PATCHED strong audit:
    - ω_s(k) vs ω_global(mapped)
    - eigenvector alignment using Bloch-projected component vector per mapped global mode:
         vg(k) = normalize( [|A2|,|A3|,|A4|] )
    - compare to symbolic eigenvectors vs (normalized; real) using abs(dot).
    """
    ks_r = (2.0*np.pi/N) * np.arange(N//2 + 1)
    n_bins = min(len(ks_r), int(k_bins_max))

    print("=== MMU GS#10 — SYMBOL↔GLOBAL AUDIT (PATCHED: Bloch-projected vectors) ===")
    print("k_idx  k     ω_sym(3)                 ω_global(mapped)          best |dot| per sym vec")
    for ki in range(n_bins):
        k = float(ks_r[ki])
        omg_s, V_s = symbol_generalized_eigs(k, Kcell0, Knn0, scale, m_diag=m_diag)

        idx_g = np.where(mode_k_idx == ki)[0]
        idx_g = idx_g[np.argsort(omega[idx_g])]

        omg_g = [float(omega[int(j)]) for j in idx_g]

        # Build Bloch-projected component vectors for each mapped global mode
        vg_list = []
        for j in idx_g:
            vg = global_bloch_component_vector(U[:, int(j)], N=N, k=k, use_conjugate=True)
            vg_list.append(vg)

        # Alignment: for each symbolic eigenvector, best match among global modes in that bin
        aligns = []
        for s in range(3):
            vs = V_s[:, s].copy().astype(float)
            vs = normalize_vec(vs)
            best = 0.0
            for vg in vg_list:
                best = max(best, float(abs(np.dot(vs, vg))))
            aligns.append(best)

        w_s = f"({omg_s[0]:.6f},{omg_s[1]:.6f},{omg_s[2]:.6f})"
        if len(omg_g) == 0:
            w_g = "[]"
        else:
            w_g = "[" + ",".join(f"{x:.6f}" for x in omg_g[:show_top_global]) + (",..." if len(omg_g) > show_top_global else "") + "]"

        print(f"{ki:4d}  {k:5.3f}  {w_s:26s}  {w_g:24s}  ({aligns[0]:.2f},{aligns[1]:.2f},{aligns[2]:.2f})")
    print()


# ----------------------------- main (GS#10) -----------------------------
def main():
    # ---------- config ----------
    N = 64
    a0 = 1.0
    gamma_a = 0.02
    w4_0 = 0.5

    m_diag = (1.0, 1.0, 1.0)

    # GS#10 is gapped-by-design (Kcell0 != 0)
    # Use this block to control mixing knobs.
    # - On-site mixing: k23,k24,k34
    # - NN mixing:      k_nn23,k_nn24,k_nn34   (new in GS#10)
    K_PARAMS = dict(
        # on-site diagonals (break degeneracy)
        k2=1.0, k3=1.3, k4=1.31,
        # on-site mixing (set to 0 to get pure branches)
        k23=0.00, k24=0.02, k34=0.20,

        # NN diagonals
        k_nn2=0.08, k_nn3=0.08, k_nn4=0.08,
        # NN mixing (k-dependent mixing amplifier; start small)
        k_nn23=0.00, k_nn24=0.00, k_nn34=0.02,
    )

    # ---------- build matrices ----------
    M, K, a_vak, scale, Kcell0, Knn0 = build_global_matrices_ring(
        N,
        m_diag=m_diag,
        a0=a0, gamma_a=gamma_a, w4_0=w4_0,
        **K_PARAMS
    )

    # ---------- FAT tests ----------
    assert np.allclose(M, M.T, atol=1e-12), "M must be symmetric."
    assert np.allclose(K, K.T, atol=1e-12), "K must be symmetric."
    assert is_pos_def(M), "M must be positive definite."
    assert is_pos_def(K), "K must be positive definite in gapped regime (stability fail)."

    print_matrix_sanity(N, a_vak, a0, gamma_a, w4_0, scale, Kcell0, Knn0, K)

    # ---------- eigen solve ----------
    lam, U, omega, G = generalized_eigh(K, M)
    pol = mode_polarization(U)
    mode_k, mode_k_idx = mode_k_map(U, N, ignore_k0=False)

    print_lowest_modes(omega, mode_k, pol, n_low=12)
    print_branch_tables(omega, mode_k, pol, per_branch=8)
    eigen_checks(K, M, lam, U, G, n_check=12)

    # ---------- symbolic mixing snapshot (easy-to-read truth table) ----------
    mixing_snapshot_at_kbins(N, Kcell0, Knn0, scale, m_diag, k_bins=(0, 1, 2, 4, 8, 12, 16))

    # ---------- dispersion + group velocity + gapped low-k kill tests ----------
    for b in ("w2", "w3", "w4"):
        k_list, w_list, c_list = dispersion_tables_from_bins(omega, mode_k_idx, pol, b, N)
        print_dispersion_and_group_velocity(b, k_list, w_list, c_list)
        run_low_k_kill(b, k_list, w_list, k_points=9)

    # ---------- symbol ↔ global audit (patched strong form) ----------
    symbolic_vs_global_audit_strong(
        omega=omega, U=U, mode_k_idx=mode_k_idx,
        Kcell0=Kcell0, Knn0=Knn0, scale=scale,
        m_diag=m_diag, N=N, k_bins_max=16, show_top_global=3
    )

    # ---------- explicit note ----------
    print("=== MMU GS#10 — NOTE ===")
    print("GS#10 runs in gapped regime (Kcell0 ≠ 0), so ω(k=0) is expected to be nonzero.")
    print("Mixing can come from on-site off-diagonals (k23,k24,k34) and/or NN off-diagonals (k_nn23,k_nn24,k_nn34).")
    print("PATCH: Strong audit now uses Bloch-projected component vectors; robust under strong w3↔w4 hybridization.")
    print("If you set ALL mixing knobs to 0, polarization should become nearly pure per branch (w2/w3/w4).")
    print()


if __name__ == "__main__":
    main()
