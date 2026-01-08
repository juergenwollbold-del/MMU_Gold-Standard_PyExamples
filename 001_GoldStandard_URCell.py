"""
MMU Goldstandard UR-Cell (Thin Core)
- 3 DOF: w = [w2, w3, w4]
- Canonical dynamics: M wdd + C wd + K(a) w = F(t)
- Drive on w2, observe responses on w3 and w4 over time
- Mandatory diagnostics: K positive definite, energy/work balance (if driven)

Dependencies: numpy, matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt


# ----------------------------
# 1) Canonical UR-cell setup
# ----------------------------
def build_mck(params):
    # Mass matrix (symmetric PD)
    M = np.diag([params["m2"], params["m3"], params["m4"]]).astype(float)

    # Damping (symmetric PSD)
    C = np.diag([params["c2"], params["c3"], params["c4"]]).astype(float)

    # Base stiffness K0 (symmetric)
    k2, k3, k4 = params["k2_0"], params["k3_0"], params["k4_0"]
    k23, k24, k34 = params["k23_0"], params["k24_0"], params["k34_0"]

    K0 = np.array(
        [
            [k2,  k23, k24],
            [k23, k3,  k34],
            [k24, k34, k4],
        ],
        dtype=float
    )
    return M, C, K0


def scale_stiffness(K0, a_hat):
    # Canonical scaling: K(a) = K0 / a^3
    return K0 / (a_hat ** 3)


def update_geometry(w, params):
    # Minimal canonical geometry hook:
    # a_int = a0 + gamma * w4   (bounded)
    a0 = params["a0"]
    gamma = params["gamma"]
    a_hat = a0 + gamma * w[2]
    return np.clip(a_hat, params["a_min"], params["a_max"])


def is_pos_def(A):
    # Symmetric PD check via eigenvalues
    evals = np.linalg.eigvalsh((A + A.T) * 0.5)
    return bool(np.all(evals > 0.0)), evals


# ----------------------------
# 2) Canonical drive + energy
# ----------------------------
def external_force(t, params):
    # Drive only w2
    F0 = params["F0"]
    wD = params["omega_drive"]
    return np.array([F0 * np.sin(wD * t), 0.0, 0.0], dtype=float)


def energies(w, v, K, M):
    KE = 0.5 * float(v.T @ (M @ v))
    PE = 0.5 * float(w.T @ (K @ w))
    return KE, PE, KE + PE


# ----------------------------
# 3) Integrator: Velocity-Verlet (with damping handled explicitly)
# ----------------------------
def simulate(params):
    M, C, K0 = build_mck(params)
    Minv = np.linalg.inv(M)

    n = int(params["T"] / params["dt"])
    t = np.linspace(0.0, params["T"], n, endpoint=False)

    w = np.array(params["w0"], dtype=float).reshape(3)
    v = np.array(params["v0"], dtype=float).reshape(3)

    W_ext = 0.0
    W_damp = 0.0

    W = np.zeros((n, 3))
    V = np.zeros((n, 3))
    A = np.zeros(n)
    Etot = np.zeros(n)
    Wext_hist = np.zeros(n)
    Wdamp_hist = np.zeros(n)

    # initial K(a) and stability check
    a_hat = update_geometry(w, params)
    K = scale_stiffness(K0, a_hat)
    okK, evalsK = is_pos_def(K)
    print("[Stability] K positive definite:", okK, " eigenvalues:", evalsK)

    for i in range(n):
        ti = t[i]

        # geometry -> stiffness
        a_hat = update_geometry(w, params)
        K = scale_stiffness(K0, a_hat)
        A[i] = a_hat

        # forces at current step
        F = external_force(ti, params)

        # acceleration (semi-explicit damping): a = M^-1 (F - C v - K w)
        acc = Minv @ (F - C @ v - K @ w)

        # Verlet position update
        w_new = w + v * params["dt"] + 0.5 * acc * (params["dt"] ** 2)

        # forces at next step (use t+dt, and v predictor for damping term consistency)
        F_next = external_force(ti + params["dt"], params)

        a_hat_next = update_geometry(w_new, params)
        K_next = scale_stiffness(K0, a_hat_next)

        # predict v half-step (for damping evaluation)
        v_half = v + 0.5 * acc * params["dt"]
        acc_next = Minv @ (F_next - C @ v_half - K_next @ w_new)

        # Verlet velocity update
        v_new = v + 0.5 * (acc + acc_next) * params["dt"]

        # energy + work balance (incremental)
        # external work: F · v * dt  (use mid/updated velocity for better stability)
        v_mid = 0.5 * (v + v_new)
        W_ext += float(F.T @ v_mid) * params["dt"]
        W_damp += float(v_mid.T @ (C @ v_mid)) * params["dt"]

        KE, PE, E = energies(w_new, v_new, K_next, M)

        W[i, :] = w_new
        V[i, :] = v_new
        Etot[i] = E
        Wext_hist[i] = W_ext
        Wdamp_hist[i] = W_damp

        w, v = w_new, v_new

    return t, W, V, A, Etot, Wext_hist, Wdamp_hist


# ----------------------------
# 4) Run + mandatory plots
# ----------------------------
if __name__ == "__main__":
    params = dict(
        # geometry
        a0=1.0, gamma=0.02, a_min=0.95, a_max=1.05,

        # masses
        m2=1.0, m3=1.0, m4=1.0,

        # damping (keep small, but nonzero to reach steady-state)
        c2=0.01, c3=0.01, c4=0.01,

        # base stiffnesses (choose stable, weakly coupled)
        k2_0=1.00, k3_0=1.30, k4_0=1.31,
        k23_0=0.02, k24_0=0.01, k34_0=0.03,

        # drive
        F0=0.20,
        omega_drive=1.15,

        # initial conditions
        w0=[0.0, 0.0, 0.0],
        v0=[0.0, 0.0, 0.0],

        # numerics
        dt=0.002,
        T=40.0,
    )

    t, W, V, a_hat, Etot, Wext, Wdamp = simulate(params)

    # Plot 1: internal coordinates (w2,w3,w4)
    plt.figure()
    plt.plot(t, W[:, 0], label="w2 (drive axis)")
    plt.plot(t, W[:, 1], label="w3 (torsion/spin axis)")
    plt.plot(t, W[:, 2], label="w4 (geometry axis)")
    plt.xlabel(r"$\tau$ (simulation time)")
    plt.ylabel(r"$w$")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Plot 2: geometry scale a_int(t)
    plt.figure()
    plt.plot(t, a_hat, label=r"$a_{\mathrm{int}}/a_0$")
    plt.xlabel(r"$\tau$")
    plt.ylabel(r"$a$")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Plot 3: energy + work balance (mandatory when driven)
    # Expect: Etot(t) - Etot(0) ≈ W_ext - W_damp   (numerical drift should be small)
    plt.figure()
    plt.plot(t, Etot, label="E_total")
    plt.plot(t, Etot[0] + (Wext - Wdamp), label="E0 + W_ext - W_damp")
    plt.xlabel(r"$\tau$")
    plt.ylabel("Energy (arb.)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.show()
