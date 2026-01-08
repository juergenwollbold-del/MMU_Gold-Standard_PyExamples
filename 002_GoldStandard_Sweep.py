#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MMU GS#2 — Gold Standard Frequency Sweep (w2-drive) + Steady-Window FFT
(Corrected FFT peak logic: band-limited + true local-peak picking)

Key fix vs your version:
- Your FFT was accidentally selecting high-frequency / Nyquist-edge bins (ω≈π/dt ~ 314 rad/τ),
  which is *not* physical here (your eigenmodes are ~1 rad/τ).
- We now:
  (1) band-limit the FFT search to a physically relevant range (default 0.1..5 rad/τ)
  (2) pick only *local maxima* (true peaks), not just the 2 largest bins
  (3) add an explicit FFT validity check and print "FFT_INVALID" if violated.

This keeps GS#2 "thin core" behavior auditable and prevents false Lamb-like Δω values.
"""

from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# User knobs (GS#2 defaults)
# -----------------------------
CFG = dict(
    # Sweep
    w_min=0.80,          # rad/τ
    w_max=1.40,          # rad/τ
    n_w=101,             # sweep points
    # Time integration
    dt=0.01,
    T=200.0,             # total simulation time
    steady_frac=0.33,    # last 33% used as steady window
    # Drive on w2
    F0=0.35,
    drive_ramp_tau=10.0, # smooth ramp-in time
    # Damping (small but nonzero for steady state)
    c2=0.010,
    c3=0.010,
    c4=0.010,
    # Mass matrix (dimensionless internal units)
    m2=1.0,
    m3=1.0,
    m4=1.0,
    # Stiffness baseline (dimensionless internal units)
    k2=1.00,
    k3=1.30,
    k4=1.31,
    # Couplings (symmetric)
    k23=0.02,
    k24=0.01,
    k34=0.03,
    # Geometry coupling (OFF by default for GS#2)
    use_geometry=False,
    gamma_a=0.00,        # a_int = a0 + gamma_a*w4
    a0=1.0,
    a_clip=(0.95, 1.05),
    # FFT (Gold Standard guardrails)
    fft_band=(0.10, 5.0),     # only search peaks in this ω-range [rad/τ]
    fft_min_prom=0.05,        # minimal relative prominence threshold (dimensionless)
    # Diagnostics / plots
    show_plots=True,
    make_summary_plot=True,
    # Fat Tests toggles (OFF by default)
    fat_dt_scan=False,
    dt_scan_list=(0.02, 0.01, 0.005),
)

# -----------------------------
# Helpers
# -----------------------------
def build_mck(cfg: dict, a_hat: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build symmetric M, C, K. If use_geometry, apply canonical K scaling 1/a^3."""
    M = np.diag([cfg["m2"], cfg["m3"], cfg["m4"]]).astype(float)
    C = np.diag([cfg["c2"], cfg["c3"], cfg["c4"]]).astype(float)

    K0 = np.array([
        [cfg["k2"],   cfg["k23"], cfg["k24"]],
        [cfg["k23"],  cfg["k3"],  cfg["k34"]],
        [cfg["k24"],  cfg["k34"], cfg["k4"]],
    ], dtype=float)

    if cfg["use_geometry"]:
        K = K0 / (a_hat**3)  # canonical scaling k(a) ∝ a^-3
    else:
        K = K0.copy()

    return M, C, K


def is_pos_def(A: np.ndarray, tol: float = 1e-12) -> tuple[bool, np.ndarray]:
    """Positive-definite check via eigenvalues of symmetric matrix."""
    evals = np.linalg.eigvalsh(0.5 * (A + A.T))
    return bool(np.all(evals > tol)), evals


def steady_slice(n: int, frac: float) -> slice:
    i0 = int((1.0 - frac) * n)
    return slice(i0, n)


def ramp(t: float, tau: float) -> float:
    """Smooth 0->1 ramp; avoids hard switching transients."""
    if tau <= 0:
        return 1.0
    x = np.clip(t / tau, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * x)


def eig_modes(M: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generalized eigenmodes of M^{-1}K (symmetric M, K).
    Returns (omega, eigenvectors, eigenvalues_lambda).
    Canon rule: do NOT clip negative eigenvalues silently.
    """
    Minv = np.linalg.inv(M)
    A = Minv @ K
    A = 0.5 * (A + A.T)

    lam, vec = np.linalg.eigh(A)
    omega = np.full_like(lam, np.nan, dtype=float)

    pos = lam > 0.0
    omega[pos] = np.sqrt(lam[pos])
    return omega, vec, lam


def _local_maxima_indices(y: np.ndarray) -> np.ndarray:
    """Indices i where y[i] is a strict local maximum."""
    if len(y) < 3:
        return np.array([], dtype=int)
    return np.where((y[1:-1] > y[0:-2]) & (y[1:-1] > y[2:]))[0] + 1


def fft_top2_peaks_bandlimited(
    signal: np.ndarray,
    dt: float,
    w_band: tuple[float, float],
    min_rel_prom: float = 0.05
) -> tuple[float, float, float, bool]:
    """
    Return (omega1, omega2, delta_omega, ok) from FFT magnitude peaks.
    Fixes the common GS failure mode: selecting Nyquist-edge bins.

    - Removes DC, applies Hann window.
    - rFFT -> ω axis
    - Band-limit to w_band = (w_lo, w_hi)
    - Use only *local maxima* as peaks
    - Enforce a minimal relative prominence vs max magnitude in band
    """
    n = len(signal)
    if n < 32:
        return np.nan, np.nan, np.nan, False

    sig = signal - np.mean(signal)
    win = np.hanning(n)
    sigw = sig * win

    Y = np.fft.rfft(sigw)
    freqs = np.fft.rfftfreq(n, d=dt)   # cycles/τ
    omegas = 2.0 * np.pi * freqs       # rad/τ
    mag = np.abs(Y)

    w_lo, w_hi = float(w_band[0]), float(w_band[1])
    if w_hi <= w_lo:
        return np.nan, np.nan, np.nan, False

    mask = (omegas >= w_lo) & (omegas <= w_hi)
    if np.sum(mask) < 16:
        return np.nan, np.nan, np.nan, False

    om = omegas[mask]
    mg = mag[mask]

    # peak candidates = local maxima
    pk = _local_maxima_indices(mg)
    if pk.size == 0:
        return np.nan, np.nan, np.nan, False

    # prominence-like filter (simple, robust):
    # keep peaks above min_rel_prom * max(mag_in_band)
    mg_max = float(np.max(mg))
    thr = mg_max * float(min_rel_prom)
    pk = pk[mg[pk] >= thr]
    if pk.size < 2:
        return np.nan, np.nan, np.nan, False

    # pick top2 by magnitude
    top2 = pk[np.argsort(mg[pk])[-2:]][::-1]
    w1 = float(om[top2[0]])
    w2 = float(om[top2[1]])
    if w2 > w1:
        w1, w2 = w2, w1
    return w1, w2, abs(w1 - w2), True


# -----------------------------
# Core simulation (Velocity Verlet)
# -----------------------------
def simulate_one(cfg: dict, omega_drive: float) -> dict:
    """
    Time-evolve M wdd + C wd + K(a) w = F(t) with drive on w2.
    Returns time series + diagnostics + steady metrics + FFT peaks.
    """
    dt = float(cfg["dt"])
    n_steps = int(np.round(cfg["T"] / dt)) + 1
    t = np.linspace(0.0, cfg["T"], n_steps)

    # initial state
    w = np.zeros(3, dtype=float)
    v = np.zeros(3, dtype=float)

    # geometry init
    a_hat = float(cfg["a0"])

    # build matrices at start
    M, C, K = build_mck(cfg, a_hat)

    # diagnostics: K positive definite
    K_pd, K_eigs = is_pos_def(K)
    if not K_pd:
        print(f"[WARN] K not positive definite at ω_drive={omega_drive:.4f}. eigs={K_eigs}")

    Minv = np.linalg.inv(M)

    # storage
    W = np.zeros((n_steps, 3), dtype=float)
    V = np.zeros((n_steps, 3), dtype=float)
    A = np.zeros(n_steps, dtype=float)

    E = np.zeros(n_steps, dtype=float)
    Wext = np.zeros(n_steps, dtype=float)
    Wdamp = np.zeros(n_steps, dtype=float)

    def pot_energy(w_: np.ndarray, K_: np.ndarray) -> float:
        return 0.5 * float(w_.T @ (K_ @ w_))

    def kin_energy(v_: np.ndarray, M_: np.ndarray) -> float:
        return 0.5 * float(v_.T @ (M_ @ v_))

    def F_ext(ti: float) -> np.ndarray:
        r = ramp(ti, cfg["drive_ramp_tau"])
        return np.array([cfg["F0"] * r * np.sin(omega_drive * ti), 0.0, 0.0], dtype=float)

    # initial acceleration
    Fi0 = F_ext(t[0])
    a_vec = Minv @ (Fi0 - (C @ v) - (K @ w))

    E[0] = kin_energy(v, M) + pot_energy(w, K)
    W[0] = w
    V[0] = v
    A[0] = a_hat

    for i in range(1, n_steps):
        ti = t[i - 1]

        # explicit geometry update (auditable)
        if cfg["use_geometry"]:
            a_cont = cfg["a0"] + cfg["gamma_a"] * w[2]  # w4-driven
            a_hat = float(np.clip(a_cont, cfg["a_clip"][0], cfg["a_clip"][1]))
            M, C, K = build_mck(cfg, a_hat)
            Minv = np.linalg.inv(M)

        # Velocity Verlet with damping evaluated at mid-step (v_half)
        v_half = v + 0.5 * dt * a_vec
        w_new = w + dt * v_half

        Fi = F_ext(t[i])
        a_new = Minv @ (Fi - (C @ v_half) - (K @ w_new))
        v_new = v_half + 0.5 * dt * a_new

        # energies + work bookkeeping
        E[i] = kin_energy(v_new, M) + pot_energy(w_new, K)

        dW_ext = float(Fi @ v_half) * dt
        dW_damp = float(v_half.T @ (C @ v_half)) * dt
        Wext[i] = Wext[i - 1] + dW_ext
        Wdamp[i] = Wdamp[i - 1] + dW_damp

        # store + advance
        w, v, a_vec = w_new, v_new, a_new
        W[i] = w
        V[i] = v
        A[i] = a_hat

    # steady window metrics on w2
    ws = steady_slice(n_steps, cfg["steady_frac"])
    w2_steady = W[ws, 0]
    A_max = float(np.max(np.abs(w2_steady)))
    A_rms = float(np.sqrt(np.mean(w2_steady**2)))

    # corrected FFT peak extraction on w3, w4 (band-limited, local maxima)
    w3_steady = W[ws, 1]
    w4_steady = W[ws, 2]
    w_band = tuple(cfg["fft_band"])
    prom = float(cfg["fft_min_prom"])

    w3_p1, w3_p2, w3_d, w3_ok = fft_top2_peaks_bandlimited(w3_steady, dt, w_band, prom)
    w4_p1, w4_p2, w4_d, w4_ok = fft_top2_peaks_bandlimited(w4_steady, dt, w_band, prom)

    # eigen reference at a0 (geometry OFF)
    M0, _, K0 = build_mck({**cfg, "use_geometry": False}, cfg["a0"])
    omega_eig, vec, lam = eig_modes(M0, K0)

    out = dict(
        omega_drive=omega_drive,
        t=t, W=W, V=V, A=A,
        E=E, Wext=Wext, Wdamp=Wdamp,
        A_max=A_max, A_rms=A_rms,
        w3_peaks=(w3_p1, w3_p2, w3_d, w3_ok),
        w4_peaks=(w4_p1, w4_p2, w4_d, w4_ok),
        K_pd=K_pd, K_eigs=K_eigs,
        omega_eig=omega_eig,
        eig_lambda=lam,
        eigvec=vec,
    )
    return out


# -----------------------------
# Sweep runner
# -----------------------------
def run_sweep(cfg: dict) -> dict:
    ws = np.linspace(cfg["w_min"], cfg["w_max"], cfg["n_w"])
    Amax = np.zeros_like(ws)
    Arms = np.zeros_like(ws)
    w3_deltas = np.full_like(ws, np.nan, dtype=float)
    w4_deltas = np.full_like(ws, np.nan, dtype=float)

    for i, wdrv in enumerate(ws):
        res = simulate_one(cfg, float(wdrv))
        Amax[i] = res["A_max"]
        Arms[i] = res["A_rms"]
        w3_deltas[i] = res["w3_peaks"][2] if res["w3_peaks"][3] else np.nan
        w4_deltas[i] = res["w4_peaks"][2] if res["w4_peaks"][3] else np.nan

        if i in (0, len(ws)//2, len(ws)-1):
            tag = "OK" if res["w3_peaks"][3] else "FFT_INVALID"
            print(f"[Sweep] ω_drive={wdrv:.4f}  A_rms={Arms[i]:.4e}  "
                  f"Δω(w3)={w3_deltas[i]:.4e}  {tag}  K_PD={res['K_pd']}")

    i_best = int(np.argmax(Arms))
    w_best = float(ws[i_best])
    best = simulate_one(cfg, w_best)

    return dict(
        ws=ws,
        Amax=Amax,
        Arms=Arms,
        w3_deltas=w3_deltas,
        w4_deltas=w4_deltas,
        best=best,
        i_best=i_best,
    )


# -----------------------------
# Plotting
# -----------------------------
def plot_results(cfg: dict, sweep: dict) -> None:
    ws = sweep["ws"]
    Arms = sweep["Arms"]
    Amax = sweep["Amax"]
    best = sweep["best"]

    if cfg["make_summary_plot"]:
        plt.figure()
        plt.plot(ws, Arms, label=r"$A_{\mathrm{rms}}$ (steady w2)")
        plt.plot(ws, Amax, label=r"$A_{\max}$ (steady w2)")
        plt.xlabel(r"drive frequency $\omega_{\mathrm{drive}}$ [rad/$\tau$]")
        plt.ylabel("response amplitude (internal units)")
        plt.title("MMU GS#2: frequency sweep (drive on w2)")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()

    t = best["t"]
    W = best["W"]
    A = best["A"]

    plt.figure()
    plt.plot(t, W[:, 0], label="w2 (drive axis)")
    plt.plot(t, W[:, 1], label="w3 (torsion/spin axis)")
    plt.plot(t, W[:, 2], label="w4 (geometry axis)")
    plt.xlabel(r"$\tau$")
    plt.ylabel("w")
    plt.title("Best-response run: w2 drive → evolution of w3,w4")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.figure()
    plt.plot(t, A / cfg["a0"], label=r"$a_{\mathrm{int}}/a_0$")
    plt.xlabel(r"$\tau$")
    plt.ylabel("a")
    plt.title("Geometry diagnostic")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    E = best["E"]
    Wext = best["Wext"]
    Wdamp = best["Wdamp"]
    E0 = E[0]
    balance = E0 + Wext - Wdamp

    plt.figure()
    plt.plot(t, E, label="E_total")
    plt.plot(t, balance, label="E0 + W_ext - W_damp", linestyle="--")
    plt.xlabel(r"$\tau$")
    plt.ylabel("Energy (arb.)")
    plt.title("Energy diagnostic (driven): balance check")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    # Print key diagnostics
    print("\n=== MMU GS#2 summary (corrected FFT) ===")
    print(f"[Stability] K positive definite: {best['K_pd']}  eigenvalues: {best['K_eigs']}")
    print(f"[Best] omega_drive* = {best['omega_drive']:.6f} rad/τ  A_rms={best['A_rms']:.6e}  A_max={best['A_max']:.6e}")

    w3p = best["w3_peaks"]
    w4p = best["w4_peaks"]

    if w3p[3]:
        print(f"[FFT steady window] w3 peaks (band {cfg['fft_band']}): ω1={w3p[0]:.6f}, ω2={w3p[1]:.6f}, Δω={w3p[2]:.6e}")
    else:
        print(f"[FFT steady window] w3: FFT_INVALID (no two reliable peaks in band {cfg['fft_band']})")

    if w4p[3]:
        print(f"[FFT steady window] w4 peaks (band {cfg['fft_band']}): ω1={w4p[0]:.6f}, ω2={w4p[1]:.6f}, Δω={w4p[2]:.6e}")
    else:
        print(f"[FFT steady window] w4: FFT_INVALID (no two reliable peaks in band {cfg['fft_band']})")

    print(f"[Eigen] ω_eig(a0): {best['omega_eig']}")
    if np.any(best["eig_lambda"] < 0):
        print(f"[WARN] Negative eigenvalue(s) in M^-1K: {best['eig_lambda']}  -> unstable / non-physical")
    print("Rule check: energy curve should track balance curve closely (numerical error small).")

    plt.show()


# -----------------------------
# Fat Test: dt robustness
# -----------------------------
def fat_dt_scan(cfg: dict) -> None:
    base_dt = cfg["dt"]
    print("\n=== FAT TEST: dt scan (robustness) ===")
    for dt in cfg["dt_scan_list"]:
        cfg2 = {**cfg, "dt": float(dt)}
        sweep = run_sweep(cfg2)
        best = sweep["best"]
        ok_tag = "OK" if best["w3_peaks"][3] else "FFT_INVALID"
        print(f"dt={dt:>8.5f}  ω*={best['omega_drive']:.6f}  A_rms={best['A_rms']:.4e}  {ok_tag}  K_PD={best['K_pd']}")
    cfg["dt"] = base_dt


def main() -> None:
    M, _, K = build_mck(CFG, CFG["a0"])
    K_pd, K_eigs = is_pos_def(K)

    print("=== MMU GS#2 — Frequency Sweep + Steady FFT (w2-drive) ===")
    print(f"Config: w=[{CFG['w_min']},{CFG['w_max']}], n_w={CFG['n_w']}, dt={CFG['dt']}, T={CFG['T']}, steady_frac={CFG['steady_frac']}")
    print(f"Couplings: k23={CFG['k23']}, k24={CFG['k24']}, k34={CFG['k34']}")
    print(f"Geometry: use={CFG['use_geometry']}, gamma_a={CFG['gamma_a']}")
    print(f"FFT band: {CFG['fft_band']} rad/τ, min_rel_prom={CFG['fft_min_prom']}")
    print(f"[Stability@a0] K positive definite: {K_pd}  eigenvalues: {K_eigs}")

    sweep = run_sweep(CFG)

    if CFG["fat_dt_scan"]:
        fat_dt_scan(CFG)

    if CFG["show_plots"]:
        plot_results(CFG, sweep)


if __name__ == "__main__":
    main()
