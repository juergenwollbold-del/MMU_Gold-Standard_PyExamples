MMU Gold Standard Simulation Toolkit

Deterministic reference implementations for lattice-based field equations, dispersion relations, and Lorentz consistency tests

Overview

This repository contains the MMU Gold Standard (GS) simulation suite:
a curated set of deterministic, audit-heavy Python reference codes implementing the core numerical structures of the Methane Metauniverse (MMU) framework.

The focus is not optimization, but correctness, stability, and falsifiability.

Each script is designed as a trust anchor:

reproducible,

internally cross-validated,

and explicitly checked against analytical / symbolic expectations.

Scientific Scope

The toolkit implements and verifies:

Discrete field equations on elastic lattices

Generalized eigenvalue problems 
𝐾
𝑢
=
𝜆
𝑀
𝑢
Ku=λMu

Dispersion relations 
𝜔
(
𝑘
)
ω(k) on 1D chains and rings

Acoustic vs gapped regimes

Group velocity extraction

Lorentz consistency (low-k kill tests)

Time-domain integration of the field equation

Energy conservation and damping audits

Bloch wave-packet propagation

Strong symbolic ↔ global numerical cross-validation

The code explicitly avoids hidden assumptions and treats numerical stability as a first-class object of study.

Repository Structure

Each file is self-contained and can be run independently.

001_GoldStandard_URCell.py
    Minimal UR-cell (3 DOF) definition and matrix sanity checks

002_GoldStandard_Sweep.py
    Parameter sweeps and stability envelopes

003_GoldStandard_ParameterAblation.py
    Controlled removal of couplings to test necessity

004_GoldStandard_1DLinear.py
    1D chain with open boundaries

006_GoldStandard_1DRing.py
    Periodic ring lattice (Bloch modes)

007_GoldStandard_1DRingGroupVelocity.py
    Dispersion and group velocity extraction

008_GoldStandard_1DRingField.py
    Field equation in k-space and real space

009_GoldStandard_1DRingAcousticLimit.py
    Acoustic (gapless) regime and null-mode handling

010_GoldStandard_GAPSplitting.py
    Controlled degeneracy breaking and mode mixing

011_GoldStandard_FieldEquation.py
    Time-domain integration of the MMU field equation
    – energy audit
    – FFT mode check
    – Bloch wave-packet test

    Canon_MMU_Simulation.pdf
    Formal definition of the Gold Standard rules,
    invariants, and numerical acceptance criteria.
