from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .forecasts import LABELS  # noqa: E402

COLORS = {
    "static": "#8a8a8a",
    "ewma_slow": "#257de0",
    "ewma_fast": "#f47230",
    "ewma_down": "#6c5ce7",
    "gjr_t": "#00b894",
    "jump_split": "#f2a600",
    "arji_split": "#ee7fac",
}


def style(ax, title: str | None = None):
    ax.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9c9c9c")
    ax.tick_params(colors="#555555", labelsize=8)
    if title:
        ax.set_title(title, fontsize=10, loc="left", color="#222222")


def line(ax, x, y, model, **kw):
    return ax.plot(x, y, color=COLORS[model], linewidth=kw.pop("linewidth", 1.6), label=LABELS[model], **kw)


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
