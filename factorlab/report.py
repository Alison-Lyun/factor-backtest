"""输出：汇总表和图。图里用英文标签，避免中文字体缺失造成乱码。"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PCT = ["ic_win_rate", "long_short_ann", "top_net_ann", "top_excess_net_ann",
       "top_max_drawdown", "top_turnover_per_period"]


def format_table(summary: pd.DataFrame) -> pd.DataFrame:
    t = summary.copy()
    for c in t.columns:
        if c in PCT:
            t[c] = t[c].map(lambda v: f"{v:.1%}")
        elif c == "periods":
            t[c] = t[c].astype(int)
        elif c == "ic_mean":
            t[c] = t[c].map(lambda v: f"{v:.3f}")
        else:
            t[c] = t[c].map(lambda v: f"{v:.2f}")
    return t


def plot_factor(name: str, ic: pd.Series, bt: dict, out_dir: str) -> str:
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    ax[0].bar(ic.index, ic.values, width=20, color="#7a9cc6")
    ax[0].axhline(0, color="k", lw=0.6)
    a2 = ax[0].twinx()
    a2.plot(ic.index, ic.cumsum(), color="#c0392b", lw=1.5)
    ax[0].set_title(f"{name}: Rank IC (bars) and cumulative IC (line)")
    g = bt["groups"].drop(columns="universe")
    (1 + g).cumprod().plot(ax=ax[1], lw=1.3)
    ax[1].set_title("Quantile portfolios NAV (G1 = lowest factor)")
    (1 + bt["long_short"]).cumprod().plot(ax=ax[2], label="long-short (gross)", lw=1.5)
    (1 + bt["excess_net"]).cumprod().plot(ax=ax[2], label="top minus universe (net of cost)", lw=1.5)
    ax[2].legend()
    ax[2].set_title("Spread NAV")
    fig.tight_layout()
    path = os.path.join(out_dir, f"{name}.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
