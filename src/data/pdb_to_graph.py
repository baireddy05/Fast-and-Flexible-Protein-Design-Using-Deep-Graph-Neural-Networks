"""PDB chain coordinate parser and standard amino-acid residue table."""
import numpy as np

RES3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "MSE": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y",
    "VAL": "V",
}


def parse_chain(pdb_path, chain_id=None, model=1):
    """Return (seq_str, ca_coords[N,3] float32, chain_id). Skips non-standard residues."""
    import biotite.structure.io.pdb as pdb_io

    f = pdb_io.PDBFile.read(pdb_path)
    s = f.get_structure(model=model)
    if chain_id is None:
        chains = sorted(set(s.chain_id.tolist()))
        best, best_n = chains[0], -1
        for c in chains:
            n = int(((s.chain_id == c) & (s.atom_name == "CA")).sum())
            if n > best_n:
                best, best_n = c, n
        chain_id = best
    s = s[s.chain_id == chain_id]
    try:
        alt = s.altloc_id
        s = s[(alt == "") | (alt == "A")]
    except AttributeError:
        pass
    s = s[s.atom_name == "CA"]
    seq, xyz = [], []
    for res_name, coord in zip(s.res_name.tolist(), np.asarray(s.coord)):
        a = RES3TO1.get(res_name.strip().upper())
        if a is None:
            continue
        seq.append(a)
        xyz.append(coord)
    return "".join(seq), np.array(xyz, dtype=np.float32), chain_id
