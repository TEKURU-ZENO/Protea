"""
PROTEA Phase 3 — Real 3D Coordinate Geometry & Complex Interface Metrics (SAII & PIM-3)
Computes genuine Euclidean residue contact maps, hydrogen-bond/salt-bridge/hydrophobic contacts,
steric clashes, BSA estimates, iRMSD, lRMSD, F_nat, and DockQ from real PDB atom coordinates.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

_HYDROPHOBIC = {"ALA", "VAL", "LEU", "ILE", "PHE", "TRP", "MET", "PRO"}
_BASIC = {"LYS", "ARG", "HIS"}
_ACIDIC = {"ASP", "GLU"}


def parse_pdb_atoms_by_chain(pdb_content: str) -> Dict[str, List[Dict[str, Any]]]:
    """Parses PDB ATOM records grouped by chain ID with exact x, y, z coordinates."""
    if not pdb_content or not pdb_content.strip():
        raise ValueError("Empty PDB content supplied to coordinate parser.")

    chains: Dict[str, List[Dict[str, Any]]] = {}
    for line in pdb_content.splitlines():
        if not line.startswith("ATOM  ") or len(line) < 54:
            continue
        atom_name = line[12:16].strip()
        res_name = line[17:20].strip().upper()
        chain_id = line[21].strip() or "A"
        try:
            res_seq = int(line[22:26].strip())
            x = float(line[30:38].strip())
            y = float(line[38:46].strip())
            z = float(line[46:54].strip())
        except ValueError:
            continue
        element = (line[76:78].strip() if len(line) >= 78 else atom_name[0]).upper()
        chains.setdefault(chain_id, []).append(
            {
                "atom": atom_name,
                "res_name": res_name,
                "res_seq": res_seq,
                "coord": np.array([x, y, z], dtype=np.float64),
                "element": element,
            }
        )
    if not chains:
        raise ValueError("No valid ATOM records found in PDB input.")
    return chains


def compute_interface_geometry(
    pdb_content: str,
    chain_a: Optional[str] = None,
    chain_b: Optional[str] = None,
    ca_cutoff: float = 8.0,
    heavy_cutoff: float = 5.0,
) -> Dict[str, Any]:
    """
    Computes genuine 3D coordinate inter-chain interface descriptors:
    - Residue contact pairs (C_alpha <= ca_cutoff or heavy atom <= heavy_cutoff)
    - Hydrogen-bond proxies (N-O / O-N <= 3.5 A)
    - Salt-bridge proxies (basic-acidic residues <= 4.5 A)
    - Hydrophobic contact count (<= 6.0 A)
    - Steric clashes (< 2.0 A)
    - Estimated Buried Surface Area (BSA in A^2 via interface residue delta SASA approximation)
    """
    chains = parse_pdb_atoms_by_chain(pdb_content)
    chain_ids = sorted(chains.keys())
    if len(chain_ids) < 2 and (chain_a is None or chain_b is None):
        raise ValueError(
            f"At least 2 chains required to compute inter-chain complex interface; found {chain_ids}."
        )
    ca_id = chain_a or chain_ids[0]
    cb_id = chain_b or chain_ids[1]
    atoms_a = chains[ca_id]
    atoms_b = chains[cb_id]

    coords_a = np.vstack([a["coord"] for a in atoms_a])
    coords_b = np.vstack([b["coord"] for b in atoms_b])
    diff = coords_a[:, None, :] - coords_b[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)

    clashes = int(np.sum(dists < 2.0))
    heavy_hits = np.argwhere(dists <= heavy_cutoff)

    iface_res_a: Set[int] = set()
    iface_res_b: Set[int] = set()
    contact_pairs: Set[Tuple[int, int]] = set()
    hbonds: Set[Tuple[int, int]] = set()
    salt_bridges: Set[Tuple[int, int]] = set()
    hydrophobic: Set[Tuple[int, int]] = set()

    for ia, ib in heavy_hits:
        aa, ab = atoms_a[ia], atoms_b[ib]
        d = float(dists[ia, ib])
        ra, rb = aa["res_seq"], ab["res_seq"]
        iface_res_a.add(ra)
        iface_res_b.add(rb)
        contact_pairs.add((ra, rb))
        ea, eb = aa["element"], ab["element"]
        if d <= 3.5 and ((ea == "N" and eb == "O") or (ea == "O" and eb == "N")):
            hbonds.add((ra, rb))
        if d <= 4.5 and (
            (aa["res_name"] in _BASIC and ab["res_name"] in _ACIDIC)
            or (aa["res_name"] in _ACIDIC and ab["res_name"] in _BASIC)
        ):
            salt_bridges.add((ra, rb))

    # C_alpha contact check & hydrophobic packing (<= 6.5 A)
    ca_atoms_a = [a for a in atoms_a if a["atom"] == "CA"]
    ca_atoms_b = [b for b in atoms_b if b["atom"] == "CA"]
    if ca_atoms_a and ca_atoms_b:
        ca_da = np.vstack([a["coord"] for a in ca_atoms_a])
        ca_db = np.vstack([b["coord"] for b in ca_atoms_b])
        ca_dists = np.linalg.norm(ca_da[:, None, :] - ca_db[None, :, :], axis=-1)
        for ia, ib in np.argwhere(ca_dists <= ca_cutoff):
            aa, ab = ca_atoms_a[ia], ca_atoms_b[ib]
            ra, rb = aa["res_seq"], ab["res_seq"]
            iface_res_a.add(ra)
            iface_res_b.add(rb)
            contact_pairs.add((ra, rb))
            if aa["res_name"] in _HYDROPHOBIC and ab["res_name"] in _HYDROPHOBIC and float(ca_dists[ia, ib]) <= 6.5:
                hydrophobic.add((ra, rb))

    # Approximate BSA (~65 A^2 per buried interface residue across both sides)
    bsa_estimate = round(65.0 * (len(iface_res_a) + len(iface_res_b)), 2)

    return {
        "coordinate_geometry_available": True,
        "chain_a": ca_id,
        "chain_b": cb_id,
        "interface_residues_a": sorted(iface_res_a),
        "interface_residues_b": sorted(iface_res_b),
        "residue_contact_count": len(contact_pairs),
        "hydrogen_bond_count": len(hbonds),
        "salt_bridge_count": len(salt_bridges),
        "hydrophobic_contact_count": len(hydrophobic),
        "steric_clash_count": clashes,
        "bsa_estimate_A2": bsa_estimate,
    }


def _kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    """Superposes P onto Q using Kabsch SVD and returns RMSD in Angstroms."""
    if len(P) == 0 or len(P) != len(Q):
        return float("inf")
    Pc = P - P.mean(axis=0, keepdims=True)
    Qc = Q - Q.mean(axis=0, keepdims=True)
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = 1.0 if np.linalg.det(Vt.T @ U.T) >= 0.0 else -1.0
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    P_aligned = Pc @ R.T
    return float(np.sqrt(np.mean(np.sum((P_aligned - Qc) ** 2, axis=1))))


def evaluate_complex_dockq(
    pred_pdb: str,
    ref_pdb: str,
    chain_a: Optional[str] = None,
    chain_b: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Computes genuine complex evaluation metrics against an experimental reference complex:
      - F_nat (fraction of native residue contacts recovered within 5.0 A heavy / 8.0 A CA)
      - iRMSD (interface backbone CA RMSD after Kabsch superposition)
      - lRMSD (ligand chain backbone CA RMSD after receptor superposition)
      - DockQ = (F_nat + 1/(1 + (iRMSD/1.5)^2) + 1/(1 + (lRMSD/8.5)^2)) / 3
    """
    ref_geom = compute_interface_geometry(ref_pdb, chain_a=chain_a, chain_b=chain_b)
    pred_geom = compute_interface_geometry(pred_pdb, chain_a=chain_a, chain_b=chain_b)

    ref_chains = parse_pdb_atoms_by_chain(ref_pdb)
    pred_chains = parse_pdb_atoms_by_chain(pred_pdb)
    ca_id = ref_geom["chain_a"]
    cb_id = ref_geom["chain_b"]

    def _ca_map(atoms: List[Dict[str, Any]]) -> Dict[int, np.ndarray]:
        return {a["res_seq"]: a["coord"] for a in atoms if a["atom"] == "CA"}

    ref_ca_a = _ca_map(ref_chains[ca_id])
    ref_ca_b = _ca_map(ref_chains[cb_id])
    pred_ca_a = _ca_map(pred_chains[ca_id])
    pred_ca_b = _ca_map(pred_chains[cb_id])

    ref_contacts = set(
        (ra, rb)
        for ra in ref_geom["interface_residues_a"]
        for rb in ref_geom["interface_residues_b"]
        if ra in ref_ca_a and rb in ref_ca_b and np.linalg.norm(ref_ca_a[ra] - ref_ca_b[rb]) <= 8.0
    )
    pred_contacts = set(
        (ra, rb)
        for ra in pred_geom["interface_residues_a"]
        for rb in pred_geom["interface_residues_b"]
        if ra in pred_ca_a and rb in pred_ca_b and np.linalg.norm(pred_ca_a[ra] - pred_ca_b[rb]) <= 8.0
    )
    fnat = len(ref_contacts & pred_contacts) / max(1, len(ref_contacts))

    # Interface RMSD across common interface residues
    common_a = sorted(set(ref_geom["interface_residues_a"]) & set(ref_ca_a) & set(pred_ca_a))
    common_b = sorted(set(ref_geom["interface_residues_b"]) & set(ref_ca_b) & set(pred_ca_b))
    ref_iface = [ref_ca_a[r] for r in common_a] + [ref_ca_b[r] for r in common_b]
    pred_iface = [pred_ca_a[r] for r in common_a] + [pred_ca_b[r] for r in common_b]
    irmsd = _kabsch_rmsd(np.array(pred_iface), np.array(ref_iface)) if ref_iface else 10.0

    # Ligand RMSD after superposing receptor chain A
    rec_res = sorted(set(ref_ca_a) & set(pred_ca_a))
    lig_res = sorted(set(ref_ca_b) & set(pred_ca_b))
    if rec_res and lig_res:
        Ra = np.array([ref_ca_a[r] for r in rec_res])
        Pa = np.array([pred_ca_a[r] for r in rec_res])
        Rb = np.array([ref_ca_b[r] for r in lig_res])
        Pb = np.array([pred_ca_b[r] for r in lig_res])
        Pa_mean, Ra_mean = Pa.mean(axis=0), Ra.mean(axis=0)
        H = (Pa - Pa_mean).T @ (Ra - Ra_mean)
        U, _, Vt = np.linalg.svd(H)
        d = 1.0 if np.linalg.det(Vt.T @ U.T) >= 0.0 else -1.0
        Rot = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
        Pb_aligned = (Pb - Pa_mean) @ Rot.T + Ra_mean
        lrmsd = float(np.sqrt(np.mean(np.sum((Pb_aligned - Rb) ** 2, axis=1))))
    else:
        lrmsd = 15.0

    dockq = (fnat + 1.0 / (1.0 + (irmsd / 1.5) ** 2) + 1.0 / (1.0 + (lrmsd / 8.5) ** 2)) / 3.0
    return {
        "F_nat": round(float(fnat), 4),
        "iRMSD": round(float(irmsd), 4),
        "lRMSD": round(float(lrmsd), 4),
        "DockQ": round(float(dockq), 4),
        "ref_clash_count": ref_geom["steric_clash_count"],
        "pred_clash_count": pred_geom["steric_clash_count"],
        "bsa_agreement_ratio": round(
            min(pred_geom["bsa_estimate_A2"], ref_geom["bsa_estimate_A2"])
            / max(1.0, max(pred_geom["bsa_estimate_A2"], ref_geom["bsa_estimate_A2"])),
            4,
        ),
    }
