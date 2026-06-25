"""Shared plotting helpers — colorblind-safe palette + a save helper.

Used by the blog figures F1–F4. The blog production checklist requires
colorblind-safe figures at >=150 DPI with alt text, so every figure goes
through `save_fig`, which also writes a `<name>.alt.txt` sidecar caption.
"""

from __future__ import annotations

from pathlib import Path

# Okabe-Ito qualitative palette — the de-facto colorblind-safe set.
# (https://jfly.uni-koeln.de/color/) Order chosen for good adjacent contrast.
OKABE_ITO = [
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # bluish green
    "#D55E00",  # vermillion
    "#CC79A7",  # reddish purple
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#999999",  # grey
]


def color(i: int) -> str:
    """Return the i-th palette color (wraps)."""
    return OKABE_ITO[i % len(OKABE_ITO)]


def save_fig(fig, path: str | Path, caption: str = "", dpi: int = 150) -> Path:
    """Save `fig` to `path` at >=150 DPI and write an alt-text sidecar.

    Returns the image path. `caption` (if given) is both stamped small at the
    figure foot and written to `<path>.alt.txt` for accessible blog embedding.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if caption:
        fig.text(0.005, 0.002, caption, fontsize=6, ha="left", va="bottom", wrap=True)
    fig.savefig(path, dpi=max(dpi, 150), bbox_inches="tight")
    if caption:
        Path(f"{path}.alt.txt").write_text(caption.strip() + "\n")
    print(f"-> {path}")
    return path
