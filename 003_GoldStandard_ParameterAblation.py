#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MMU GS#3 — Gold Standard Parameter Ablation / Sensitivity (UR-cell)

Goal:
- Vary ONE parameter at a time (k23, k24, k34, damping) and quantify:
  (A) eigen-frequency shifts (canonical eigenproblem)
  (B) optional driven resonance shift (w2-drive, steady-window amplitude)

Script classification (mandatory):
- Canonical Simulation (time-evolved M–C–K) is used only for the optional drive test.
- The PRIMARY result is eigen-analysis (Category A: direct eigenvalues of M^{-1}K).
- No calibration. No hidden normalization. Fail-loud diagnostics.

Thin Core:
1) Baseline M,C,K (symmetric), PD check
2) Eigenmodes + participation (w2,w3,w4)
3) “Lamb-like” splitting proxy = |ω(w3-like) - ω(w4-like)| from eigenmodes
4) One-at-a-time ablation table: Δω_i, Δ(Δω_L)

Fat Tests (optional toggles):
- Driven w2 sweep around resonance to see which parameter shifts the resonance peak
"""

from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt


# -----------------------------
# Config (edit here)
# -----------------------------
CFG = dict(
    # Baseline UR-cell (dimensionless internal units)
    m2=1.0, m3=1.0, m4=1.0,
    k2=1.00, k3=1.30, k4=1.31,
    k23=0.00, k24=0.00, k34=0.03,
    c2=0.010, c3=0.010, c4=0.010,

    # Ablation ranges (one-at-a-time)
    # (Use small ranges first; large couplings may break PD/stability.)
    ablation=dict(
        k23=np.linspace(0.00, 0.06, 7),
        k24=np.linspace(0.00, 0.06, 7),
        k34=np.linspace(0.00, 0.06, 7),
        damping=np.linspace(0.00, 0.03, 7),  # applies to c2=c3=c4 in this ablation
    ),

    # Participation mode selection
    # Choose two modes that are (mostly) w3 and w4, and report their splitting.
    select_modes=("w3", "w4"),

    # FAT TEST: driven resonance check (optional)
    do_drive_test=True,
    drive=dict(
        dt=0.01,
        T=120.0,
        steady_frac=0.33,
        F0=0.25,
        ramp_tau=10.0,
        w_min=0.85,
        w_max=1.25,
        n_w=70,
    ),

    # Plots
    show_plots=True,
)


# -----------------------------
# Helpers
# -----------------------------
def build_MCK(cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    M = np.diag([cfg["m2"], cfg["m3"], cfg["m4"]]).astype(float)
    C = np.diag([cfg["c2"], cfg["c3"], cfg["c4"]]).astype(float)
    K = np.array(
        [
            [cfg["k2"],  cfg["k23"], cfg["k24"]],
            [cfg["k23"], cfg["k3"],  cfg["k34"]],
            [cfg["k24"], cfg["k34"], cfg["k4"]],
        ],
        dtype=float,
    )
    # Symmetry is mandatory
    K = 0.5 * (K + K.T)
    return M, C, K


def is_pos_def_sym(A: np.ndarray, tol: float = 1e-12) -> tuple[bool, np.ndarray]:
    evals = np.linalg.eigvalsh(0.5 * (A + A.T))
    return bool(np.all(evals > tol)), evals


def eig_modes(M: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # generalized eigenproblem Kv = λ M v  ->  (M^{-1}K) v = λ v
    Minv = np.linalg.inv(M)
    A = Minv @ K
    A = 0.5 * (A + A.T)  # keep symmetric
    lam, vec = np.linalg.eigh(A)
    # DO NOT clip negatives. Report/fail-loud upstream.
    omega = np.sqrt(np.maximum(lam, 0.0))
    return omega, vec


def participation(vec: np.ndarray) -> np.ndarray:
    p = np.abs(vec) ** 2
    return p / np.sum(p)


def pick_mode_by_axis(omega: np.ndarray, vecs: np.ndarray, axis_index: int) -> int:
    # choose mode with largest participation on a given axis (0=w2,1=w3,2=w4)
    best_i = None
    best_p = -1.0
    for i in range(vecs.shape[1]):
        p = participation(vecs[:, i])[axis_index]
        if p > best_p:
            best_p, best_i = p, i
    return int(best_i)


def ramp(t: float, tau: float) -> float:
    if tau <= 0:
        return 1.0
    x = np.clip(t / tau, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * x)


def steady_slice(n: int, frac: float) -> slice:
    i0 = int((1.0 - frac) * n)
    return slice(i0, n)


# -----------------------------
# FAT TEST: simple driven response metric (w2-drive only)
# -----------------------------
def drive_response_Arms(cfg: dict, omega_drive: float) -> float:
    # Minimal explicit integrator (semi-implicit Euler) for steady-state amplitude metric only.
    # Gold-Standard rule: fixed dt, fixed T, steady-window metric; no silent adaptive steps.
    dt = float(cfg["drive"]["dt"])
    T = float(cfg["drive"]["T"])
    n = int(np.round(T / dt)) + 1
    t = np.linspace(0.0, T, n)

    M, C, K = build_MCK(cfg)
    Kpd, _ = is_pos_def_sym(K)
    if not Kpd:
        return np.nan

    Minv = np.linalg.inv(M)
    w = np.zeros(3)
    v = np.zeros(3)

    def Fext(ti: float) -> np.ndarray:
        r = ramp(ti, cfg["drive"]["ramp_tau"])
        return np.array([cfg["drive"]["F0"] * r * np.sin(omega_drive * ti), 0.0, 0.0], float)

    for i in range(1, n):
        Fi = Fext(t[i])
        a = Minv @ (Fi - C @ v - K @ w)
        v = v + dt * a
        w = w + dt * v

    # (We didn’t store the full series to keep thin-core light.)
    # Re-run quickly with storage for w2 steady metric only (still cheap at n~12k).
    w = np.zeros(3); v = np.zeros(3)
    w2 = np.zeros(n)
    for i in range(1, n):
        Fi = Fext(t[i])
        a = Minv @ (Fi - C @ v - K @ w)
        v = v + dt * a
        w = w + dt * v
        w2[i] = w[0]

    ws = steady_slice(n, cfg["drive"]["steady_frac"])
    w2s = w2[ws]
    return float(np.sqrt(np.mean(w2s ** 2)))


def drive_best_resonance(cfg: dict) -> tuple[float, float]:
    ws = np.linspace(cfg["drive"]["w_min"], cfg["drive"]["w_max"], cfg["drive"]["n_w"])
    Arms = np.array([drive_response_Arms(cfg, float(w)) for w in ws], float)
    i = int(np.nanargmax(Arms))
    return float(ws[i]), float(Arms[i])


# -----------------------------
# Core: run one config -> metrics
# -----------------------------
def analyze_cfg(cfg: dict) -> dict:
    M, C, K = build_MCK(cfg)
    Kpd, Keigs = is_pos_def_sym(K)

    out = dict(Kpd=Kpd, Keigs=Keigs, omega=None, vecs=None, modes=None, lamb_split=np.nan)

    if not Kpd:
        # fail-loud: no eigen interpretation if K not PD (unstable)
        return out

    omega, vecs = eig_modes(M, K)

    # mode picks by axis dominance
    i_w2 = pick_mode_by_axis(omega, vecs, 0)
    i_w3 = pick_mode_by_axis(omega, vecs, 1)
    i_w4 = pick_mode_by_axis(omega, vecs, 2)

    # Lamb-like splitting: between “w3-like” and “w4-like” eigenmodes
    lamb_split = abs(float(omega[i_w3]) - float(omega[i_w4]))

    modes = dict(
        w2=(i_w2, float(omega[i_w2]), participation(vecs[:, i_w2])),
        w3=(i_w3, float(omega[i_w3]), participation(vecs[:, i_w3])),
        w4=(i_w4, float(omega[i_w4]), participation(vecs[:, i_w4])),
    )

    out.update(omega=omega, vecs=vecs, modes=modes, lamb_split=lamb_split)
    return out


# -----------------------------
# Ablation runner
# -----------------------------
def run_ablation(base_cfg: dict) -> dict:
    base = analyze_cfg(base_cfg)
    if not base["Kpd"]:
        raise RuntimeError(f"Baseline K not PD. eigs={base['Keigs']}")

    # Optional driven baseline
    if base_cfg["do_drive_test"]:
        wstar0, Arms0 = drive_best_resonance(base_cfg)
    else:
        wstar0, Arms0 = np.nan, np.nan

    results = {}
    for key, grid in base_cfg["ablation"].items():
        rows = []
        for val in grid:
            cfg = dict(base_cfg)  # shallow copy
            # apply one-at-a-time change
            if key == "damping":
                cfg["c2"] = cfg["c3"] = cfg["c4"] = float(val)
            else:
                cfg[key] = float(val)

            a = analyze_cfg(cfg)

            # Optional driven resonance shift
            if cfg["do_drive_test"] and a["Kpd"]:
                wstar, Arms = drive_best_resonance(cfg)
            else:
                wstar, Arms = np.nan, np.nan

            # eigen shifts relative to baseline (sorted by mode index in this tiny model)
            if a["Kpd"]:
                domega = a["omega"] - base["omega"]
            else:
                domega = np.array([np.nan, np.nan, np.nan])

            rows.append(dict(
                param=key,
                value=float(val),
                Kpd=bool(a["Kpd"]),
                Keig_min=float(np.min(a["Keigs"])) if a["Kpd"] else float(np.min(a["Keigs"])),
                domega0=float(domega[0]),
                domega1=float(domega[1]),
                domega2=float(domega[2]),
                lamb_split=float(a["lamb_split"]) if a["Kpd"] else np.nan,
                dlamb=float(a["lamb_split"] - base["lamb_split"]) if a["Kpd"] else np.nan,
                wstar=float(wstar),
                dwstar=float(wstar - wstar0) if np.isfinite(wstar) and np.isfinite(wstar0) else np.nan,
                Arms=float(Arms),
            ))
        results[key] = rows

    meta = dict(
        base=base,
        base_drive=dict(wstar0=wstar0, Arms0=Arms0),
    )
    return dict(meta=meta, results=results)


# -----------------------------
# Reporting + plots
# -----------------------------
def print_base(base: dict, base_drive: dict, cfg: dict) -> None:
    print("=== MMU GS#3 — Parameter Ablation / Sensitivity (UR-cell) ===")
    print("Script classification: Eigen-analysis (Category A) + optional driven resonance check (benchmark diagnostic)")
    print(f"[Baseline] K PD: {base['Kpd']}  eig(K)={base['Keigs']}")
    print(f"[Baseline] ω_eig = {np.array2string(base['omega'], precision=6)}")
    print(f"[Baseline] Lamb-like split |ω(w3-like)-ω(w4-like)| = {base['lamb_split']:.6e} rad/τ")
    m = base["modes"]
    print(f"[Modes] w2-like: i={m['w2'][0]}  ω={m['w2'][1]:.6f}  p={m['w2'][2]}")
    print(f"[Modes] w3-like: i={m['w3'][0]}  ω={m['w3'][1]:.6f}  p={m['w3'][2]}")
    print(f"[Modes] w4-like: i={m['w4'][0]}  ω={m['w4'][1]:.6f}  p={m['w4'][2]}")
    if cfg["do_drive_test"]:
        print(f"[Drive baseline] ω* (best Arms in sweep) = {base_drive['wstar0']:.6f}  Arms={base_drive['Arms0']:.6e}")
    print("Rule: if K not PD in any ablation point -> run is NON-PHYSICAL/UNSTABLE and must be treated as invalid.\n")


def print_table(rows: list[dict], title: str, cfg: dict) -> None:
    print(f"--- Ablation: {title} ---")
    header = "value    Kpd  Keig_min    dω0        dω1        dω2        d(ΔωL)     "
    if cfg["do_drive_test"]:
        header += "dω*        Arms"
    print(header)
    for r in rows:
        if not r["Kpd"]:
            line = f"{r['value']:<7.4f}  False  {r['Keig_min']:<10.3e}  (unstable)"
            print(line)
            continue
        line = (
            f"{r['value']:<7.4f}  True   {r['Keig_min']:<10.3e}  "
            f"{r['domega0']:+.3e}  {r['domega1']:+.3e}  {r['domega2']:+.3e}  "
            f"{r['dlamb']:+.3e}  "
        )
        if cfg["do_drive_test"]:
            line += f"{r['dwstar']:+.3e}  {r['Arms']:.3e}"
        print(line)
    print()


def plot_ablation(results: dict, cfg: dict) -> None:
    if not cfg["show_plots"]:
        return

    for key, rows in results.items():
        x = np.array([r["value"] for r in rows], float)
        dl = np.array([r["dlamb"] for r in rows], float)
        kpd = np.array([r["Kpd"] for r in rows], bool)

        plt.figure()
        plt.plot(x[kpd], dl[kpd], marker="o")
        plt.xlabel(key)
        plt.ylabel(r"$\Delta(\Delta\omega_L)$  (eigen, rad/$\tau$)")
        plt.title(f"GS#3 sensitivity: Lamb-like eigen splitting vs {key}")
        plt.grid(True)
        plt.tight_layout()

        if cfg["do_drive_test"]:
            dwstar = np.array([r["dwstar"] for r in rows], float)
            plt.figure()
            plt.plot(x[kpd], dwstar[kpd], marker="o")
            plt.xlabel(key)
            plt.ylabel(r"$\Delta \omega^*$  (best-drive resonance shift, rad/$\tau$)")
            plt.title(f"GS#3 sensitivity: driven resonance shift vs {key}")
            plt.grid(True)
            plt.tight_layout()

    plt.show()


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    data = run_ablation(CFG)
    base = data["meta"]["base"]
    base_drive = data["meta"]["base_drive"]

    print_base(base, base_drive, CFG)

    for key, rows in data["results"].items():
        print_table(rows, key, CFG)

    plot_ablation(data["results"], CFG)

    print("Next step (one concrete):")
    print("- Turn on ONE coupling (e.g. k23) and repeat GS#2 FFT validation to see if w3/w4 peaks become FFT_VALID,")
    print("  then compare eigen Δω_L (GS#3) vs dynamic Δω (GS#2) under the same coupling regime.")


if __name__ == "__main__":
    main()
