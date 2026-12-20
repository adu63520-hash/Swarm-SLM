"""Publication-grade Matplotlib styling enforcing Times New Roman & STIX math.

All figures produced in this project MUST import and invoke `apply_journal_style()`
prior to creating axes, ensuring 100% English labels, Times New Roman serif text,
STIX Times-compatible mathematical equations, and editable Type-42 vector PDFs
suitable for Nature Cities, Applied Energy, and Building and Environment.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

# Metric-identical Linux TrueType fallback mappings when proprietary MS TTF is absent
_LIBERATION_SERIF_VARIANTS = [
    ("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf", "normal", "normal"),
    ("/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf", "normal", "bold"),
    ("/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf", "italic", "normal"),
    ("/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf", "italic", "bold"),
]

# Colorblind-safe Okabe-Ito / Nature-style academic palette
JOURNAL_PALETTE = {
    "navy": "#1B365D",
    "crimson": "#B83A2D",
    "teal": "#1F7A7A",
    "amber": "#D9822B",
    "slate": "#5C6B73",
    "purple": "#6A4C93",
    "forest": "#2E6F40",
}


def ensure_times_new_roman_registered() -> str:
    """Ensure 'Times New Roman' resolves cleanly without falling back to sans-serif."""
    installed_names = {f.name for f in fm.fontManager.ttflist}
    if "Times New Roman" in installed_names:
        return "Times New Roman (Native TTF)"

    registered_any = False
    for ttf_path, style, weight in _LIBERATION_SERIF_VARIANTS:
        p = Path(ttf_path)
        if p.exists():
            entry = fm.FontEntry(
                fname=str(p),
                name="Times New Roman",
                style=style,
                variant="normal",
                weight=weight,
                stretch="normal",
                size="scalable",
            )
            fm.fontManager.ttflist.append(entry)
            registered_any = True

    if registered_any:
        # Clear font manager lookup cache so new alias takes immediate effect
        fm.fontManager._findfont_cached.cache_clear()  # type: ignore[attr-defined]
        return "Times New Roman (Metric-Identical Liberation Serif TTF Alias)"

    return "serif"


def apply_journal_style(base_fontsize: float = 10.5, dpi: int = 300) -> str:
    """Apply strict English international journal typography (Times New Roman + STIX)."""
    font_status = ensure_times_new_roman_registered()

    mpl.rcParams.update(
        {
            # Typography: strict Times New Roman + STIX Times-matched math
            "font.family": "Times New Roman",
            "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "Times"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": True,
            # Font sizes calibrated for 1-column (88 mm) & 2-column (180 mm) journal layouts
            "font.size": base_fontsize,
            "axes.titlesize": base_fontsize + 1.0,
            "axes.titleweight": "bold",
            "axes.labelsize": base_fontsize,
            "xtick.labelsize": base_fontsize - 1.0,
            "ytick.labelsize": base_fontsize - 1.0,
            "legend.fontsize": base_fontsize - 1.2,
            "figure.titlesize": base_fontsize + 1.5,
            # Clean academic axes & ticks
            "axes.linewidth": 0.85,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            # Vector font embedding for Adobe Illustrator / journal production
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.dpi": dpi,
            "savefig.dpi": dpi,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )
    return font_status


def save_publication_figure(fig: plt.Figure, out_stem: Path) -> tuple[Path, Path]:
    """Save figure simultaneously as editable vector PDF and 300-DPI raster PNG."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = out_stem.with_suffix(".pdf")
    png_path = out_stem.with_suffix(".png")
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    return pdf_path, png_path
