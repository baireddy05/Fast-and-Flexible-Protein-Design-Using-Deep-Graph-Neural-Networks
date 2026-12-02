"""Read observed protein chains for display and identify verified structure coordinates."""
import hashlib
import io
from functools import lru_cache

import numpy as np
from biotite import InvalidFileError
from biotite.structure import annotate_sse, filter_amino_acids, get_residue_starts, superimpose
from biotite.structure.io import pdb, pdbx
from scipy.spatial import cKDTree

from src.data.pdb_to_graph import RES3TO1
from src.eval.eval_paper_reference import reference_graph
from src.serve.pretrained import REFERENCES, ModelUnavailable, _rank_designs, load_reference, reference_file


MAX_BYTES = 10 * 1024 * 1024


def protein_atoms(text):
    stream = io.StringIO(text)
    try:
        if any(line.lstrip().lower().startswith("data_") for line in text.splitlines()[:100]):
            atoms = pdbx.get_structure(pdbx.CIFFile.read(stream), model=1)
        else:
            atoms = pdb.PDBFile.read(stream).get_structure(model=1)
        atoms = atoms[filter_amino_acids(atoms) & ~np.isin(atoms.element, ["H", "D"])]
    except (InvalidFileError, ValueError, KeyError, IndexError, TypeError, OSError) as exc:
        raise ValueError("Could not read model 1. Choose a text PDB or mmCIF coordinate file.") from exc
    if not len(atoms) or not np.isfinite(atoms.coord).all():
        raise ValueError("The first model must contain protein atoms with finite coordinates.")
    return atoms


def describe_chain(atoms, include_ribbon=False):
    boundaries = get_residue_starts(atoms, add_exclusive_stop=True)
    letters, residues, trace, keys, coords = [], [], [], [], []
    oxygens = []
    for index, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        group = atoms[start:end]
        name = group.res_name[0]
        letters.append(RES3TO1.get(name, "X"))
        residues.append(str(group.res_id[0]) + group.ins_code[0].strip())
        ca = group.coord[group.atom_name == "CA"]
        trace.append(ca[0].tolist() if len(ca) == 1 else None)
        if include_ribbon:
            oxygen = group.coord[group.atom_name == "O"]
            oxygens.append(oxygen[0].tolist() if len(oxygen) == 1 else None)
        for atom in np.argsort(group.atom_name, kind="stable"):
            keys.append((index, name, group.atom_name[atom], group.element[atom]))
            coords.append(group.coord[atom])
    report = {"sequence": "".join(letters), "residues": residues, "trace": trace}
    if include_ribbon and sum(p is not None and o is not None for p, o in zip(trace, oxygens)) >= 2:
        classes = annotate_sse(atoms) if len(trace) >= 6 else ["c"] * len(trace)
        report["ribbon"] = {"oxygen": oxygens, "classes": "".join(c or "c" for c in classes)}
    return report, keys, np.asarray(coords)


@lru_cache(maxsize=4)
def verified_atoms(code, raw_dir, expected_hash):
    path = reference_file(code, raw_dir)
    if not path.is_file():
        return None
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_hash:
        return None
    atoms = protein_atoms(data.decode("ascii"))
    _, keys, coords = describe_chain(atoms[atoms.chain_id == "A"])
    return keys, coords


def match_chain(text, selected, raw_dir, include_ribbon=False):
    atoms = protein_atoms(text)
    chains = list(dict.fromkeys(atoms.chain_id.tolist()))
    chain = chains[0] if selected is None else selected
    if chain not in chains:
        raise ValueError("The selected protein chain is absent from model 1.")
    report, keys, coords = describe_chain(atoms[atoms.chain_id == chain], include_ribbon)
    report.update(chains=chains, chain=chain, model=1, reference=None, aligned_rmsd=None)
    try:
        graphs = load_reference()[1]
    except ModelUnavailable:
        return report, coords
    best_rmsd = float("inf")
    for code in REFERENCES:
        graph = graphs.get(code)
        if graph is None or report["sequence"] != graph["sequence"]:
            continue
        reference = verified_atoms(code, raw_dir, graph["pdb_sha256"])
        if reference is None or keys != reference[0]:
            continue
        aligned, _ = superimpose(reference[1], coords)
        # Allow rigid reorientation and rounding to the PDB's three decimal places.
        deviations = np.linalg.norm(reference[1] - aligned, axis=1)
        rmsd = float(np.sqrt(np.mean(deviations**2)))
        # The ubiquitin demo accepts nearby conformations of its mapped heavy atoms.
        # The two other reference proteins use the verified deposited conformations.
        limit = 2.5 if code in ("1ubq", "1ubi") else 0.005
        if deviations.max() < limit and rmsd <= 1 and rmsd < best_rmsd:
            report.update(reference=code, aligned_rmsd=rmsd)
            best_rmsd = rmsd
    return report, coords


def inspect_structure(text, selected, raw_dir):
    report, _ = match_chain(text, selected, raw_dir, include_ribbon=True)
    return report


@lru_cache(maxsize=2)
def ubiquitin_neighbors(code, raw_dir, expected_hash):
    keys, native_coords = verified_atoms(code, raw_dir, expected_hash)
    # Two atoms may each move 2.5 Å. Only reference pairs within 17 Å can
    # therefore enter the uploaded conformation's 12 Å contact graph.
    a, b = cKDTree(native_coords).query_pairs(17.001, output_type="ndarray").T
    residue = np.asarray([key[0] for key in keys])
    keep = residue[a] != residue[b]
    a, b = a[keep], b[keep]
    i, j = residue[a], residue[b]
    return a, b, np.minimum(i,j)*76 + np.maximum(i,j)


def design_structure(text, selected, raw_dir, positions, count):
    report, coords = match_chain(text, selected, raw_dir)
    code = report["reference"]
    if code is None:
        raise ValueError("This chain is available for structural inspection only.")
    graph = load_reference()[1][code]
    uploaded = code in ("1ubq", "1ubi")
    if uploaded:
        a, b, pairs = ubiquitin_neighbors(code, raw_dir, graph["pdb_sha256"])
        distances = np.linalg.norm(coords[a] - coords[b], axis=1)
        nearest = np.full(76*76, np.inf, dtype=np.float32)
        np.minimum.at(nearest, pairs, distances)
        contacts = np.flatnonzero(nearest <= 12)
        row = {"residue_idx_1_corrected": contacts // 76, "residue_idx_2_corrected": contacts % 76,
               "distances": nearest[contacts]}
        edges, features = reference_graph(row, 76)
        graph = dict(sequence=graph["sequence"], edges=edges, features=features)
    result = _rank_designs(load_reference()[0], graph, code, positions, count)
    result["coordinate_source"] = "uploaded" if uploaded else "verified reference"
    result["contact_pairs"] = graph["edges"].size(1) // 2
    result["chain"] = report["chain"]
    return result
