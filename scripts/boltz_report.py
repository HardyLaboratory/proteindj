"""Filename conventions shared by the Boltz batch reader and report writer."""
from pathlib import Path


def cutoff_tag(value: float) -> str:
    """Preserve integer names such as 08, without truncating fractional values."""
    value = float(value)
    return f"{int(value):02d}" if value.is_integer() else str(value)


def expected_txt_path(struct_path, pae_cutoff, dist_cutoff, *, legacy=False) -> Path:
    structure = Path(struct_path)
    pae, dist = cutoff_tag(pae_cutoff), cutoff_tag(dist_cutoff)
    suffix = f"pae{pae}_dist{dist}" if legacy else f"{pae}_{dist}"
    return structure.with_name(f"{structure.stem}_{suffix}.txt")
