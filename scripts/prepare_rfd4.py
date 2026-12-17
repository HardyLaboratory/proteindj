#!/usr/bin/env python3
"""Prepare a PDB target as an RFD4 binder condition spec."""
import argparse
import json
import math
import re
from pathlib import Path

from Bio.PDB import Chain, MMCIFIO, Model, PDBParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1


def resolve_residue_spec(spec, chain_labels, renumber, description):
    """Resolve input PDB chain and residue IDs to target.cif labels and numbers."""
    resolved = set()
    for token in filter(None, (item.strip() for item in spec.split(","))):
        match = re.fullmatch(r"([A-Za-z]+)(?:(\d+)(?:-(\d+))?)?", token)
        if not match or match.group(1) not in chain_labels:
            raise ValueError(f"Invalid {description} {token!r}. Available target chain IDs: {', '.join(chain_labels)}")
        original_id = match.group(1)
        label = chain_labels[original_id]
        numbering = renumber[original_id]
        if match.group(2) is None:
            resolved.update((label, number) for number in numbering.values())
            continue
        start, end = int(match.group(2)), int(match.group(3) or match.group(2))
        if end < start:
            raise ValueError(f"Invalid {description} range: {token}")
        for number in range(start, end + 1):
            key = (number, " ")
            if key not in numbering:
                raise ValueError(f"{description.capitalize()} {original_id}{number} is absent from the target")
            resolved.add((label, numbering[key]))
    return sorted(resolved)


def observed_backbone_selections(atoms, flexible_ids):
    """Constrain only backbone atoms with coordinates in the exported CIF."""
    backbone = ("N", "CA", "C", "O")
    flexible = set(flexible_ids)
    by_residue = {}
    columns = ("label_asym_id", "label_seq_id", "label_atom_id", "Cartn_x", "Cartn_y", "Cartn_z")
    for chain, number, name, x, y, z in zip(*(atoms["_atom_site." + col] for col in columns), strict=True):
        key = (chain, int(number))
        if name in backbone and key not in flexible:
            finite = all(math.isfinite(float(value)) for value in (x, y, z))
            # Alternate locations share a selector. Only include it if all are finite.
            observed = by_residue.setdefault(key, {})
            observed[name] = observed.get(name, True) and finite

    selections = []
    for (chain, number), observed in by_residue.items():
        names = [name for name in backbone if observed.get(name)]
        if names:
            atom_spec = names[0] if len(names) == 1 else "[" + ",".join(names) + "]"
            selections.append({"select": f"sel('{chain}/*/{number}/{atom_spec}')"})
    if not selections:
        raise ValueError("Target has no finite backbone atoms to constrain outside flexible residues")
    return selections


def prepare(input_pdb, length, hotspots, output_dir, flexible_residues=""):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    structure = PDBParser(QUIET=True).get_structure("target", input_pdb)
    target = Model.Model(0)
    renumber = {}
    for chain in structure[0]:
        residues = [r for r in chain if r.id[0] == " "]
        if not residues:
            continue
        if any(seq1(r.resname, custom_map={"UNK": "X"}) == "X" for r in residues):
            raise ValueError(f"Target chain {chain.id} must contain standard amino acids")
        target_chain = Chain.Chain(chain.id)
        numbering = {}
        for index, residue in enumerate(residues, 1):
            numbering[residue.id[1:]] = index
            item = residue.copy()
            item.id = (" ", index, " ")
            target_chain.add(item)
        target.add(target_chain)
        renumber[chain.id] = numbering
    if not renumber:
        raise ValueError("The target PDB must contain at least one protein chain")
    cif = output_dir / "target.cif"
    writer = MMCIFIO()
    writer.set_structure(target)
    writer.save(str(cif))

    # RFD4 selects by mmCIF label_asym_id. ProteinDJ parameters use the original PDB chain IDs.
    atoms = MMCIF2Dict(str(cif))
    labels = dict.fromkeys(atoms["_atom_site.label_asym_id"])
    chain_labels = dict(zip(renumber, labels, strict=True))
    hotspot_ids = resolve_residue_spec(hotspots, chain_labels, renumber, "hotspot")
    flexible_ids = resolve_residue_spec(flexible_residues, chain_labels, renumber, "flexible residue")
    target_segments = [f"{label}1-{len(renumber[chain])}" for chain, label in chain_labels.items()]

    spec = {
        "binder": {
            "input": "target.cif",
            "contig": ", /0, ".join([length, *target_segments]),
            "conditions": {
                "C_SEQ": {True: [{"select": f"sel('{label}')"} for label in chain_labels.values()]},
            },
        }
    }
    if len(flexible_ids) < sum(len(numbers) for numbers in renumber.values()):
        spec["binder"]["conditions"]["C_CRDGRP"] = {1: observed_backbone_selections(atoms, flexible_ids)}
    if hotspot_ids:
        spec["binder"]["conditions"]["C_HOT"] = {
            True: [{"select": f"sel('{label}/*/{number}')"} for label, number in hotspot_ids]
        }
    (output_dir / "binder.json").write_text(json.dumps(spec, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-pdb", required=True)
    parser.add_argument("--length", required=True)
    parser.add_argument("--hotspots", default="")
    parser.add_argument("--flexible-residues", default="")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    prepare(args.input_pdb, args.length, args.hotspots, args.output_dir, args.flexible_residues)
