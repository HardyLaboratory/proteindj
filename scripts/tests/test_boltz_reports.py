"""Check report selection against the same Boltz files used by the module tests."""
import shutil
from pathlib import Path

import pytest

from analyse_boltz_batch import build_file_index, get_ipsae_min_max, process_binder

ROOT = Path(__file__).resolve().parents[2]
CALC = ROOT / "scripts/analyse_boltz_calc.py"
FIXTURES = ROOT / "tests/fixtures/tier_b_binder/boltz_output"
MODEL = "fold_0_seq_0_boltzpred"


@pytest.fixture
def index(tmp_path):
    for name in (f"{MODEL}.pdb", f"{MODEL}.json", f"plddt_{MODEL}.npz", f"pae_{MODEL}.npz"):
        shutil.copyfile(FIXTURES / name, tmp_path / name)
    return build_file_index(str(tmp_path))


def test_batch_uses_only_the_requested_report(tmp_path, index):
    # Once both files exist, directory order cannot be correct for both calls.
    for cutoff in (10, 11, 10):
        metrics, notes, _ = process_binder(MODEL, index, cutoff, 10, str(CALC), True, False)
        assert not notes
        report = tmp_path / f"{MODEL}_{cutoff}_10.txt"
        assert metrics["ipSAE_min"] == get_ipsae_min_max(report)[0]
    assert get_ipsae_min_max(tmp_path / f"{MODEL}_10_10.txt")[0] != get_ipsae_min_max(
        tmp_path / f"{MODEL}_11_10.txt"
    )[0]


def test_bundled_report_is_reused_without_overwrite(tmp_path, index, monkeypatch):
    report = f"{MODEL}_10_10.txt"
    shutil.copyfile(FIXTURES / report, tmp_path / report)
    monkeypatch.setattr("subprocess.run", lambda *a, **kw: pytest.fail("unexpected recomputation"))
    metrics, notes, _ = process_binder(MODEL, index, 10, 10, str(CALC), False, False)
    assert not notes
    assert metrics["ipSAE_min"] == get_ipsae_min_max(tmp_path / report)[0]


def test_fractional_cutoffs_do_not_overwrite_integer_reports(tmp_path, index):
    original = tmp_path / f"{MODEL}_10_10.txt"
    original.write_text("keep this integer report")
    metrics, notes, _ = process_binder(MODEL, index, 10.25, 10.5, str(CALC), True, False)
    assert original.read_text() == "keep this integer report"
    assert not notes
    report = tmp_path / f"{MODEL}_10.25_10.5.txt"
    assert metrics["ipSAE_min"] == get_ipsae_min_max(report)[0]


def test_missing_output_never_falls_back_to_a_different_cutoff(tmp_path, index, monkeypatch):
    report = f"{MODEL}_10_10.txt"
    shutil.copyfile(FIXTURES / report, tmp_path / report)
    monkeypatch.setattr("subprocess.run", lambda *a, **kw: None)
    metrics, notes, _ = process_binder(MODEL, index, 10, 12, str(CALC), True, False)
    assert metrics == {}
    assert notes
