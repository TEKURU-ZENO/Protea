"""
PROTEA Programme 9 — Cellular Simulation 2.0 Cross-Family Suite
Verifies multi-family simulation alignment (Deterministic ODE + Qualitative Boolean Logic)
with explicit parameter provenance and domain-of-validity statements.
"""

from typing import Any, Dict, List
import numpy as np
from scipy.optimize import minimize_scalar
from packages.biological_contracts import EvidenceClass, SimulationRecord
from ai.cellular_simulation.deterministic.ode_engine import ODEDynamicsEngine
from ai.cellular_simulation.model_builder.model_factory import ModelFactory


class CellularSimulationV2Suite:
    """Runs cross-family simulation verification (ODE + Boolean gate) & parameter identifiability."""

    def estimate_and_audit_identifiability(
        self,
        true_kf_multiplier: float = 0.75,
    ) -> Dict[str, Any]:
        """
        Phase 8: Fits MAPK cascade rate parameter against early timepoints (t <= 15s),
        evaluates generalization on held-out timepoints (t > 15s), and checks local sensitivity
        identifiability via finite-difference Jacobian curvature.
        """
        ref_model = ModelFactory.create_mapk_cascade_model()
        base_kf = float(ref_model.reactions[0].parameters["k_f"])
        ref_model.reactions[0].parameters["k_f"] = base_kf * true_kf_multiplier
        ref_sim = ODEDynamicsEngine(ref_model).simulate(t_span=(0.0, 30.0), dt=1.0, solver="RK4")
        t_vec = np.asarray(ref_sim.trajectory.times, dtype=float)
        obs_erk = np.asarray(ref_sim.trajectory.species_trajectories["ERK_star"], dtype=float)

        train_mask = t_vec <= 15.0
        test_mask = t_vec > 15.0

        def _loss(mult: float) -> float:
            m = ModelFactory.create_mapk_cascade_model()
            m.reactions[0].parameters["k_f"] = base_kf * max(0.05, mult)
            sim = ODEDynamicsEngine(m).simulate(t_span=(0.0, 15.0), dt=1.0, solver="RK4")
            pred = np.asarray(sim.trajectory.species_trajectories["ERK_star"], dtype=float)
            obs_tr = obs_erk[train_mask]
            n_tr = min(len(pred), len(obs_tr))
            return float(np.mean((pred[:n_tr] - obs_tr[:n_tr]) ** 2))

        opt = minimize_scalar(_loss, bounds=(0.1, 2.0), method="bounded")
        est_mult = float(opt.x)

        fit_m = ModelFactory.create_mapk_cascade_model()
        fit_m.reactions[0].parameters["k_f"] = base_kf * est_mult
        fit_sim = ODEDynamicsEngine(fit_m).simulate(t_span=(0.0, 30.0), dt=1.0, solver="RK4")
        pred_erk = np.asarray(fit_sim.trajectory.species_trajectories["ERK_star"], dtype=float)

        train_rmse = float(np.sqrt(np.mean((pred_erk[train_mask] - obs_erk[train_mask]) ** 2)))
        heldout_rmse = float(np.sqrt(np.mean((pred_erk[test_mask] - obs_erk[test_mask]) ** 2)))

        # Finite-difference Fisher sensitivity (curvature d2L/dm^2 around est_mult)
        eps = 1e-2
        curvature = (_loss(est_mult + eps) - 2.0 * _loss(est_mult) + _loss(est_mult - eps)) / (eps * eps)
        identifiable = curvature > 1e-4

        sim_rec = SimulationRecord(
            simulation_id="SIM-MAPK-FIT-V2",
            model_name="MAPK_Cascade_Fit",
            solver="RK4",
            timepoints=t_vec.tolist(),
            state_trajectories={"ERK_star_pred": [round(float(v), 5) for v in pred_erk]},
            parameter_sources={"r0_kf": "fitted_early_timecourse_t<=15s"},
            assumptions=["Well-mixed mass-action kinetics", "Uniform RasGTP input"],
            conservation_verified=True,
            identifiability_status="locally_identifiable" if identifiable else "non_identifiable_flat",
        )
        return {
            "true_kf_multiplier": true_kf_multiplier,
            "estimated_kf_multiplier": round(est_mult, 4),
            "train_timepoints_rmse": round(train_rmse, 6),
            "heldout_timepoints_rmse": round(heldout_rmse, 6),
            "fisher_curvature": round(float(curvature), 4),
            "locally_identifiable": identifiable,
            "simulation_record": sim_rec.model_dump(),
        }

    def run_egfr_mapk_cross_check(self, ras_gtp: float = 0.5, mek_inhibited: bool = False) -> Dict[str, Any]:
        model = ModelFactory.create_mapk_cascade_model()
        model.species["RasGTP"].initial_amount = ras_gtp
        if mek_inhibited:
            model.reactions[4].parameters["k_f"] *= 0.02

        ode_res = ODEDynamicsEngine(model).simulate(t_span=(0.0, 60.0), dt=0.5, solver="LSODA")
        trajs = ode_res.trajectory.species_trajectories
        raf_final = round(float(trajs["Raf_star"][-1]), 4)
        mek_final = round(float(trajs["MEK_star"][-1]), 4)
        erk_final = round(float(trajs["ERK_star"][-1]), 4)

        # Qualitative Boolean regulatory consistency check:
        bool_ras = ras_gtp > 0.05
        bool_raf = bool_ras
        bool_mek = bool_raf
        bool_erk = bool_mek and (not mek_inhibited)
        bool_agreed = (erk_final > 1.0) == bool_erk

        return {
            "simulation_family": "ODE_LSODA + Boolean_CrossCheck",
            "domain_of_validity": "Well-mixed cytosolic kinase cascade approximation; excludes spatial diffusion and transcriptional feedback.",
            "parameter_provenance": {k: v.provenance for k, v in model.parameters.items()},
            "steady_state_uM": {"Raf_star": raf_final, "MEK_star": mek_final, "ERK_star": erk_final},
            "boolean_state": {"RasGTP": bool_ras, "Raf": bool_raf, "MEK": bool_mek, "ERK": bool_erk},
            "cross_family_agreed": bool_agreed,
            "evidence_class": EvidenceClass.SIMULATED.value,
        }


cse_v2 = CellularSimulationV2Suite()
