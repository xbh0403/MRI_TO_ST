"""Regenerate the section-key PNG (now with the orientation triad) from its saved CSV,
without re-running the full 3D registration render."""
from pathlib import Path
import pandas as pd
import plot_3d_merfish_ccfv3_scatter as R

base = Path(__file__).resolve().parents[1] / "figs" / "fig1" / "registration_3d_ccfv3_merfish_sections_section_key"
df = pd.read_csv(base.with_suffix(".csv"))
R.save_section_key_png(df, base.with_suffix(".png"))
print("Wrote:", base.with_suffix(".png"))
