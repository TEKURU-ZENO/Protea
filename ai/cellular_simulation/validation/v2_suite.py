"""
PROTEA Programme 9 — Cellular Simulation 2.0 Cross-Family Suite
Verifies multi-family simulation alignment (Deterministic ODE + Qualitative Boolean Logic)
with explicit parameter provenance and domain-of-validity statements.
"""

from typing import Any, Dict
from packages.biological_contracts import EvidenceClass
from ai.cellular_simulation.deterministic.ode_engine import ODEDynamicsEngine
from ai.cellular_simulation.model_builder.model_factory import ModelFactory


class CellularSimulationV2Suite:
    """Runs cross-family simulation verification (ODE + Boolean gate)."""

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
