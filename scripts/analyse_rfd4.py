#!/usr/bin/env python3
"""Convert RFD4-generated complexes to ProteinDJ fold records."""
import argparse
import json
from itertools import chain
from pathlib import Path

from Bio.PDB import Chain, MMCIFParser, Model, PDBIO, Structure
from Bio.SeqUtils import seq1


def sequence(chain):
    return "".join(seq1(r.resname, custom_map={"UNK": "X"}) for r in chain if r.id[0] == " ")


def match_targets(target_sequences, chains, sample):
    """Return generated target chains in input order, followed by the binder."""
    sequences = {chain_id: sequence(chain) for chain_id, chain in chains.items()}
    if len(chains) != len(target_sequences) + 1:
        raise ValueError(f"Expected one binder and {len(target_sequences)} target chains in {sample}")

    # Contigs retain the target chain IDs. Use them first to distinguish identical sequences.
    matched = {chain_id: chain_id for chain_id, seq in target_sequences.items() if sequences.get(chain_id) == seq}
    remaining = {chain_id: seq for chain_id, seq in sequences.items() if chain_id not in matched}
    for target_id, seq in target_sequences.items():
        if target_id in matched:
            continue
        # Some samples use different chain IDs. Fall back to unambiguous sequence matches.
        candidates = [chain_id for chain_id, candidate in remaining.items() if candidate == seq]
        if len(candidates) != 1:
            raise ValueError(f"Could not identify unchanged target chain {target_id} unambiguously in {sample}")
        matched[target_id] = candidates[0]
        del remaining[candidates[0]]
    binder_id = next(iter(remaining))
    return [chains[matched[target_id]] for target_id in target_sequences], chains[binder_id], remaining[binder_id]


def convert(samples_dir, target_cif, start_id, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    parser = MMCIFParser(QUIET=True)
    target_parser = MMCIFParser(QUIET=True, auth_chains=False)
    target = target_parser.get_structure("target", str(target_cif))[0]
    target_sequences = {chain.id: sequence(chain) for chain in target}
    samples = sorted(Path(samples_dir).rglob("*_generated.cif"))
    if not samples:
        raise ValueError("RFD4 did not produce any *_generated.cif files")
    metadata = []
    for index, sample in enumerate(samples):
        model = next(parser.get_structure("design", str(sample)).get_models())
        chains = {chain.id: chain for chain in model if any(r.id[0] == " " for r in chain)}
        targets, binder, binder_sequence = match_targets(target_sequences, chains, sample)
        if "X" in binder_sequence:
            raise ValueError(f"Non-standard binder sequence in {sample}")
        result = Structure.Structure("design")
        result_model = Model.Model(0)
        result.add(result_model)
        next_number = 1
        # Fold filtering treats exactly two chains as a binder design.
        for name, source in (("A", binder), ("B", chain.from_iterable(targets))):
            new_chain = Chain.Chain(name)
            for residue in source:
                if residue.id[0] != " ":
                    continue
                item = residue.copy()
                item.id = (" ", next_number, " ")
                new_chain.add(item)
                next_number += 1
            result_model.add(new_chain)
        fold_id = start_id + index
        pdb = output_dir / f"fold_{fold_id}.pdb"
        writer = PDBIO()
        writer.set_structure(result)
        writer.save(str(pdb))
        record = {"fold_id": fold_id, "rfd4_source": sample.name, "sequence": binder_sequence}
        (output_dir / f"fold_{fold_id}.json").write_text(json.dumps(record))
        metadata.append(record)
    with (output_dir / "rfd4_metadata.jsonl").open("w") as handle:
        for record in metadata:
            handle.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-dir", required=True)
    parser.add_argument("--target-cif", required=True)
    parser.add_argument("--start-id", type=int, required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    convert(args.samples_dir, args.target_cif, args.start_id, args.output_dir)
