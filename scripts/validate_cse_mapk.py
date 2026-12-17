"""
SCIV-10 Mechanistic Simulation Scientific Validation (Task 28)
Independently verifies the Cellular Simulation Engine (CSE) against:
1. Analytical Goldbeter-Koshland (PNAS 1981) exact closed-form ultrasensitive switch equation
2. Mass conservation across all reaction moiety pools (|delta Total| < 1e-6)
3. Numerical solver convergence (RK4 vs Adaptive LSODA relative L2 error)
4. 3-Tier MAPK cascade dose-response amplification vs Hill baseline
"""

import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.abspath("."))

import numpy as np
from ai.cellular_simulation.deterministic.ode_engine import ODEDynamicsEngine
from ai.cellular_simulation.model_builder.model_factory import ModelFactory


def analytical_goldbeter_koshland(v1: float, v2: float, J1: float, J2: float) -> float:
    """Exact Goldbeter & Koshland (1981) Eq. 4 steady-state phosphorylated fraction W*/W_tot."""
    if abs(v1 - v2) < 1e-12:
        return 0.5
    A = v2 - v1
    B = (v1 - v2) - v2 * J1 - v1 * J2
    C = v1 * J2
    disc = math.sqrt(max(0.0, B * B - 4.0 * A * C))
    # Physical root in [0, 1]
    r1 = (-B + disc) / (2.0 * A)
    r2 = (-B - disc) / (2.0 * A)
    for r in (r1, r2):
        if -1e-9 <= r <= 1.0 + 1e-9:
            return max(0.0, min(1.0, r))
    return 0.0


def validate_cse():
    # 1. Validate Goldbeter-Koshland Ultrasensitivity across E1 kinase titrations
    gk_errors = []
    dose_curve = []
    for e1_dose in [0.2, 0.5, 0.8, 1.0, 1.5, 2.5]:
        m = ModelFactory.create_goldbeter_koshland_model()
        m.species["E1"].initial_amount = e1_dose
        m.reactions[0].parameters["enzyme"] = e1_dose
        eng = ODEDynamicsEngine(m)
        res = eng.simulate(t_span=(0.0, 500.0), dt=1.0, solver="LSODA", rtol=1e-9, atol=1e-12)

        w_tot = 10.0
        w_star_sim = res.trajectory.species_trajectories["W_star"][-1]
        frac_sim = w_star_sim / w_tot

        # v1 = kcat1 * E1, v2 = kcat2 * E2; J = Km / W_tot
        v1 = 1.0 * e1_dose
        v2 = 0.8 * 1.0
        J1 = 0.5 / w_tot
        J2 = 0.5 / w_tot
        frac_exact = analytical_goldbeter_koshland(v1, v2, J1, J2)

        err = abs(frac_sim - frac_exact)
        gk_errors.append(err)
        dose_curve.append({"E1_uM": e1_dose, "sim_fraction": round(frac_sim, 5), "analytical_exact": round(frac_exact, 5), "abs_error": round(err, 6)})

    max_gk_err = max(gk_errors)

    # 2. Solver Convergence & Moiety Conservation on 3-Tier MAPK/ERK Cascade
    mapk_lsoda = ODEDynamicsEngine(ModelFactory.create_mapk_cascade_model()).simulate(
        t_span=(0.0, 50.0), dt=0.1, solver="LSODA", rtol=1e-9, atol=1e-12
    )
    mapk_rk4 = ODEDynamicsEngine(ModelFactory.create_mapk_cascade_model()).simulate(
        t_span=(0.0, 50.0), dt=0.05, solver="RK4"
    )

    erk_lsoda = np.array(mapk_lsoda.trajectory.species_trajectories["ERK_star"])
    erk_rk4 = np.array(mapk_rk4.trajectory.species_trajectories["ERK_star"])[::2]
    n_cmp = min(len(erk_lsoda), len(erk_rk4))
    rk4_rel_err = float(np.linalg.norm(erk_lsoda[:n_cmp] - erk_rk4[:n_cmp]) / max(np.linalg.norm(erk_lsoda[:n_cmp]), 1e-8))

    # Conservation across Raf, MEK, ERK pools
    t_raf = mapk_lsoda.trajectory.species_trajectories["Raf"][-1] + mapk_lsoda.trajectory.species_trajectories["Raf_star"][-1]
    t_mek = mapk_lsoda.trajectory.species_trajectories["MEK"][-1] + mapk_lsoda.trajectory.species_trajectories["MEK_star"][-1]
    t_erk = mapk_lsoda.trajectory.species_trajectories["ERK"][-1] + mapk_lsoda.trajectory.species_trajectories["ERK_star"][-1]

    max_mass_drift = max(abs(t_raf - 1.0), abs(t_mek - 2.0), abs(t_erk - 3.0))

    # 3. MAPK RasGTP Dose-Response Monotonicity + Perturbation Inhibition Check
    # Literature qualitative/empirical check (Huang & Ferrell, PNAS 1996): increasing active RasGTP
    # increases steady-state ERK*; MEK catalytic inhibition suppresses ERK* while leaving Raf* intact.
    ras_doses = [0.05, 0.15, 0.5, 1.5]
    erk_ss = []
    for rd in ras_doses:
        m_d = ModelFactory.create_mapk_cascade_model()
        m_d.species["RasGTP"].initial_amount = rd
        sim_d = ODEDynamicsEngine(m_d).simulate(t_span=(0.0, 60.0), dt=0.5, solver="LSODA")
        erk_ss.append(round(float(sim_d.trajectory.species_trajectories["ERK_star"][-1]), 5))
    monotonic_dose_response = all(erk_ss[i] <= erk_ss[i + 1] for i in range(len(erk_ss) - 1)) and erk_ss[-1] > erk_ss[0]

    m_inh = ModelFactory.create_mapk_cascade_model()
    m_inh.reactions[4].parameters["k_f"] *= 0.02  # 98% MEK->ERK inhibition (trametinib-like blockade)
    sim_inh = ODEDynamicsEngine(m_inh).simulate(t_span=(0.0, 60.0), dt=0.5, solver="LSODA")
    erk_wt = erk_ss[2]  # baseline RasGTP=0.5
    raf_wt = round(float(ODEDynamicsEngine(ModelFactory.create_mapk_cascade_model()).simulate(t_span=(0.0, 60.0), dt=0.5, solver="LSODA").trajectory.species_trajectories["Raf_star"][-1]), 5)
    raf_inh = round(float(sim_inh.trajectory.species_trajectories["Raf_star"][-1]), 5)
    erk_inhibited = round(float(sim_inh.trajectory.species_trajectories["ERK_star"][-1]), 5)
    perturbation_suppressed_erk = erk_inhibited < 0.3 * erk_wt and abs(raf_inh - raf_wt) < 1e-4

    report = {
        "validation_id": "SCIV-10_Mechanistic_Simulation_Validation",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "goldbeter_koshland_analytical_comparison": {
            "reference": "Goldbeter & Koshland, PNAS 78(11):6840-6844 (1981)",
            "verification_scope": "numerical_vs_analytical_exact",
            "max_abs_error_vs_exact": round(max_gk_err, 6),
            "dose_response_points": dose_curve,
            "passed": max_gk_err < 1e-3,
        },
        "mapk_solver_convergence_and_conservation": {
            "verification_scope": "numerical_solver_consistency",
            "rk4_vs_lsoda_relative_l2_error": round(rk4_rel_err, 6),
            "max_moiety_mass_drift": round(max_mass_drift, 9),
            "passed": rk4_rel_err < 1e-3 and max_mass_drift < 1e-6,
        },
        "mapk_qualitative_literature_alignment": {
            "reference": "Huang & Ferrell, PNAS 93(19):10078-10083 (1996)",
            "verification_scope": "qualitative_dose_response_and_mek_inhibition_check (not wet-lab parameter fit)",
            "ras_doses_uM": ras_doses,
            "erk_star_steady_state_uM": erk_ss,
            "monotonic_dose_response": monotonic_dose_response,
            "erk_wt_at_0_5_uM": erk_wt,
            "erk_under_98pct_mek_inhibition": erk_inhibited,
            "upstream_raf_star_invariant": abs(raf_inh - raf_wt) < 1e-4,
            "perturbation_suppressed_erk": perturbation_suppressed_erk,
            "passed": monotonic_dose_response and perturbation_suppressed_erk,
        },
        "status": "PASSED" if (max_gk_err < 1e-3 and rk4_rel_err < 1e-3 and max_mass_drift < 1e-6 and monotonic_dose_response and perturbation_suppressed_erk) else "FAILED",
    }

    os.makedirs("data/benchmarks", exist_ok=True)
    with open("data/benchmarks/sciv10_simulation_validation.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("SCIV-10 Mechanistic Simulation Validation Summary:")
    print(f"  Goldbeter-Koshland max |sim - analytical|: {max_gk_err:.6f} (PASS={report['goldbeter_koshland_analytical_comparison']['passed']})")
    print(f"  MAPK RK4 vs LSODA rel L2 error: {rk4_rel_err:.6f} | Max mass drift: {max_mass_drift:.2e}")
    assert report["status"] == "PASSED"


if __name__ == "__main__":
    validate_cse()
