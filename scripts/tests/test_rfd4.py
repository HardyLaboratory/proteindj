"""Focused conversion checks for the RFD4 pathway."""
import json
import tempfile
import unittest
from pathlib import Path

import yaml
from Bio.PDB import Chain, MMCIFIO, MMCIFParser, Model, PDBIO, PDBParser, Structure

from analyse_rfd4 import convert
from prep_boltz_yaml import process_pdb_files
from prepare_rfd4 import prepare
from use_rfd4_sequences import run


ROOT = Path(__file__).resolve().parents[2]


class RFD4ConversionTests(unittest.TestCase):
    def test_target_hotspots_and_generated_sequence_enter_refolding(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            prepare(ROOT / "benchmarkdata/5o45_pd-l1.pdb", "60-100", "A56,A115", work)
            spec = json.loads((work / "binder.json").read_text())["binder"]
            self.assertEqual(spec["contig"], "60-100, /0, A1-115")
            self.assertEqual([entry["select"] for entry in spec["conditions"]["C_HOT"]["true"]],
                             ["sel('A/*/40')", "sel('A/*/99')"])

            target = next(MMCIFParser(QUIET=True).get_structure("target", str(work / "target.cif")).get_chains())
            sample = Structure.Structure("sample")
            model = Model.Model(0)
            sample.add(model)
            # Deliberately place the target first: converter must identify it by sequence.
            target_copy = target.copy()
            target_copy.id = "Z"
            model.add(target_copy)
            binder = Chain.Chain("Q")
            for index, residue in enumerate(list(target)[:8], 1):
                item = residue.copy()
                item.id = (" ", index, " ")
                item.resname = "ALA"
                binder.add(item)
            model.add(binder)
            writer = MMCIFIO()
            writer.set_structure(sample)
            samples = work / "inference_samples" / "binder_0"
            samples.mkdir(parents=True)
            writer.save(str(samples / "binder_0_generated.cif"))

            folds = work / "folds"
            convert(work / "inference_samples", work / "target.cif", 4, folds)
            output = PDBParser(QUIET=True).get_structure("fold", str(folds / "fold_4.pdb"))
            self.assertEqual([chain.id for chain in output[0]], ["A", "B"])
            self.assertEqual(len(list(output[0]["A"].get_residues())), 8)
            self.assertEqual(len(list(output[0]["B"].get_residues())), 115)

            sequences = work / "sequences"
            run(folds, sequences, None, None, None, None)
            self.assertTrue((sequences / "fold_4_seq_0.pdb").exists())
            record = json.loads((sequences / "rfd4_seq_metadata.jsonl").read_text())
            self.assertEqual((record["fold_id"], record["seq_id"], record["seq_length"]), (4, 0, 8))

            rejected = work / "rejected"
            run(folds, rejected, None, None, None, 2.0)
            self.assertFalse((rejected / "fold_4_seq_0.pdb").exists())
            self.assertTrue((rejected / "rfd4_seq_metadata.jsonl").exists())

    def test_missing_hotspot_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "absent"):
                prepare(ROOT / "benchmarkdata/5o45_pd-l1.pdb", "60", "A999", tmp)

    def test_multichain_target_keeps_chain_specific_conditions_and_exports_two_chains(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            fixture = PDBParser(QUIET=True).get_structure("fixture", str(ROOT / "benchmarkdata/5o45_pd-l1.pdb"))
            original = Model.Model(0)
            for chain_id, offset in (("Y", 0), ("B", 60)):
                chain = Chain.Chain(chain_id)
                for residue in list(fixture[0]["A"])[:8]:
                    item = residue.copy()
                    for atom in item.get_unpacked_list():
                        atom.coord[0] += offset
                    chain.add(item)
                original.add(chain)
            pdb_writer = PDBIO()
            pdb_writer.set_structure(original)
            pdb_writer.save(str(work / "target.pdb"))

            prepare(work / "target.pdb", "60", "Y17-18,B17", work, "B,Y18")
            spec = json.loads((work / "binder.json").read_text())["binder"]
            self.assertEqual(spec["contig"], "60, /0, A1-8, /0, B1-8")
            conditions = spec["conditions"]
            self.assertEqual(conditions["C_SEQ"]["true"], [{"select": "sel('A')"}, {"select": "sel('B')"}])
            self.assertEqual(conditions["C_CRDGRP"]["1"], [
                {"select": "sel('A/*/*/[N,CA,C,O]')"}, {"select": "sel('B/*/*/[N,CA,C,O]')"},
            ])
            self.assertEqual(conditions["C_HOT"]["true"], [
                {"select": "sel('A/*/1')"}, {"select": "sel('A/*/2')"}, {"select": "sel('B/*/1')"},
            ])
            self.assertEqual(conditions["C_CRDGRP"]["null"], [
                {"select": "sel('A/*/2/[N,CA,C,O]')"},
                *[{"select": f"sel('B/*/{index}/[N,CA,C,O]')"} for index in range(1, 9)],
            ])

            target = MMCIFParser(QUIET=True, auth_chains=False).get_structure("target", str(work / "target.cif"))[0]
            sample = Model.Model(0)
            # All three chains have the same sequence. Use target IDs to recover the input order before combining them.
            binder = target["A"].copy()
            binder.id = "C"
            for chain in (target["B"].copy(), binder, target["A"].copy()):
                sample.add(chain)
            cif_writer = MMCIFIO()
            cif_writer.set_structure(sample)
            cif_writer.save(str(work / "binder_0_generated.cif"))

            folds = work / "folds"
            convert(work, work / "target.cif", 0, folds)
            run(folds, work / "sequences", None, None, None, None)
            design = work / "sequences" / "fold_0_seq_0.pdb"
            output = PDBParser(QUIET=True).get_structure("fold", str(design))[0]
            self.assertEqual([chain.id for chain in output], ["A", "B"])
            self.assertEqual([r.id[1] for r in output["B"]], list(range(9, 25)))
            self.assertAlmostEqual(output["B"][9]["CA"].coord[0], target["A"][1]["CA"].coord[0])
            self.assertAlmostEqual(output["B"][17]["CA"].coord[0], target["B"][1]["CA"].coord[0])
            refold = work / "refold"
            process_pdb_files(design.parent, refold, use_template=True, template_exclude_chain="A")
            config = yaml.safe_load((refold / "fold_0_seq_0.yaml").read_text())
            # Boltz detects the coordinate break inside pooled target B.
            self.assertEqual([entry["protein"]["id"] for entry in config["sequences"]], ["A", "B", "C"])
            self.assertEqual([entry["chain_id"] for entry in config["templates"]], ["B", "C"])

    def test_flexible_residues_remove_only_coordinate_conditioning(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            # A56 is deliberately both flexible and a hotspot: interaction conditioning and
            # coordinate conditioning are independent and should coexist.
            prepare(ROOT / "benchmarkdata/5o45_pd-l1.pdb", "60", "A56", work, "A17-19,A21,A56")
            conditions = json.loads((work / "binder.json").read_text())["binder"]["conditions"]

            self.assertEqual(conditions["C_SEQ"], {
                "true": [{"select": "sel('A')"}],
            })
            self.assertEqual(
                conditions["C_CRDGRP"]["null"],
                [
                    {"select": "sel('A/*/1/[N,CA,C,O]')"},
                    {"select": "sel('A/*/2/[N,CA,C,O]')"},
                    {"select": "sel('A/*/3/[N,CA,C,O]')"},
                    {"select": "sel('A/*/5/[N,CA,C,O]')"},
                    {"select": "sel('A/*/40/[N,CA,C,O]')"},
                ],
            )
            self.assertEqual(conditions["C_HOT"]["true"], [{"select": "sel('A/*/40')"}])

    def test_whole_target_can_be_structurally_flexible(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            prepare(ROOT / "benchmarkdata/5o45_pd-l1.pdb", "60", "", work, "A")
            conditions = json.loads((work / "binder.json").read_text())["binder"]["conditions"]
            self.assertEqual(len(conditions["C_CRDGRP"]["null"]), 115)
            self.assertNotIn("C_HOT", conditions)

    def test_invalid_flexible_residues_rejected(self):
        for flexible, message in (("B17", "Available target chain IDs: A"), ("A999", "absent"), ("A20-17", "range")):
            with self.subTest(flexible=flexible), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaisesRegex(ValueError, message):
                    prepare(ROOT / "benchmarkdata/5o45_pd-l1.pdb", "60", "", tmp, flexible)


if __name__ == "__main__":
    unittest.main()
