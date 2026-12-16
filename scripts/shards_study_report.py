"""Summarise results/shards/throughput_raw.jsonl: medians + spread per config, tables and plots."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results" / "shards"
PLOTS = RES / "plots"
# categorical slots 1-3 (blue, orange, aqua) for layouts; one-hue ordinal blue ramp for shard size
LAYOUT_STYLE = {"wds": ("#257de0", "o", "WebDataset tar"), "parquet": ("#f47230", "s", "Parquet"),
                "perfile": ("#00b894", "^", "one file per field")}
SIZE_STYLE = {"small": ("#84b9f3", "o"), "medium": ("#257de0", "s"), "large": ("#0f4a96", "D")}
KEYS = ["study", "storage", "dataset", "layout", "size", "workers", "buffer", "mode", "pin", "amp"]


def load() -> pd.DataFrame:
    rows = []
    for ln in (RES / "throughput_raw.jsonl").read_text().splitlines():
        if ln.strip():
            r = json.loads(ln)
            rows.append({**{k: r["config"].get(k) for k in KEYS}, "rep": r["config"]["rep"],
                         **{k: v for k, v in r.items() if k != "config"}})
    df = pd.DataFrame(rows)
    for k in KEYS:
        df[k] = df[k].astype(object).where(df[k].notna(), "-")
    return df


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(KEYS, dropna=False)
    s = g.agg(n=("samples_per_s", "size"), samples=("samples", "first"),
              sps_median=("samples_per_s", "median"), sps_min=("samples_per_s", "min"),
              sps_max=("samples_per_s", "max"), mbps_median=("MB_per_s", "median"),
              mbps_min=("MB_per_s", "min"), mbps_max=("MB_per_s", "max"),
              first_batch_s_median=("first_batch_s", "median"),
              same_group_adjacent=("same_group_adjacent", "median"), order_spearman=("order_spearman", "median"),
              load1_median=("load1", "median")).reset_index()
    s["spread_pct"] = ((s["sps_max"] - s["sps_min"]) / s["sps_median"] * 100).round(1)
    return s.round(3)


def _ax_style(ax, title, ylabel):
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=8)


def _errline(ax, x, sub, color, marker, label, ycol="sps"):
    ax.errorbar(x, sub[f"{ycol}_median"], yerr=[sub[f"{ycol}_median"] - sub[f"{ycol}_min"],
                                              sub[f"{ycol}_max"] - sub[f"{ycol}_median"]],
                color=color, marker=marker, markersize=6, linewidth=2, capsize=3, label=label,
                markeredgecolor="white", markeredgewidth=1)


def plots(s: pd.DataFrame) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    PLOTS.mkdir(parents=True, exist_ok=True)
    out = []
    grid = s[s["study"] == "grid"]
    for ds in ("kitti", "lerobot"):
        # layouts at medium shard size, local vs s3
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
        for ax, st in zip(axes, ("local", "s3")):
            for lay, (c, m, lab) in LAYOUT_STYLE.items():
                sub = grid[(grid.dataset == ds) & (grid.storage == st) & (grid.layout == lay)
                           & (grid["size"].isin(["medium", "-"]))].sort_values("workers")
                if len(sub):
                    _errline(ax, sub["workers"].astype(int), sub, c, m, lab)
            _ax_style(ax, f"{ds}: {'local disk' if st == 'local' else 'MinIO (S3 API)'}", "samples/s (median, min-max)")
            ax.set_xlabel("DataLoader num_workers", fontsize=9)
            ax.set_xticks([0, 1, 2, 4, 8])
        axes[0].legend(fontsize=8, frameon=False)
        fig.tight_layout()
        p = PLOTS / f"layouts_{ds}.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        out.append(p.name)
        # shard size effect
        fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharey="row")
        for i, fmt in enumerate(("wds", "parquet")):
            for j, st in enumerate(("local", "s3")):
                ax = axes[i][j]
                for size, (c, m) in SIZE_STYLE.items():
                    sub = grid[(grid.dataset == ds) & (grid.storage == st) & (grid.layout == fmt)
                               & (grid["size"] == size)].sort_values("workers")
                    if len(sub):
                        _errline(ax, sub["workers"].astype(int), sub, c, m, size)
                _ax_style(ax, f"{ds} {LAYOUT_STYLE[fmt][2]}, {st}", "samples/s")
                ax.set_xticks([0, 1, 2, 4, 8])
                ax.set_xlabel("num_workers", fontsize=9)
        axes[0][0].legend(title="shard size", fontsize=8, title_fontsize=8, frameon=False)
        fig.tight_layout()
        p = PLOTS / f"shard_size_{ds}.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        out.append(p.name)
    sh = s[s["study"] == "shuffle"]
    if len(sh):
        fig, axes = plt.subplots(2, 2, figsize=(10, 6.0))
        for j, ds in enumerate(("kitti", "lerobot")):
            for lay in ("wds", "parquet"):
                c, m, lab = LAYOUT_STYLE[lay]
                sub = sh[(sh.dataset == ds) & (sh.layout == lay)].sort_values("buffer")
                x = list(range(len(sub)))
                _errline(axes[0][j], x, sub, c, m, lab)
                axes[1][j].plot(x, sub["same_group_adjacent"], color=c, marker=m, linewidth=2, label=lab,
                                markeredgecolor="white")
                axes[0][j].set_xticks(x, [str(int(b)) for b in sub["buffer"]])
                axes[1][j].set_xticks(x, [str(int(b)) for b in sub["buffer"]])
            pf = sh[(sh.dataset == ds) & (sh.layout == "perfile") & (sh.buffer == 1)]
            if len(pf):
                axes[1][j].axhline(float(pf["same_group_adjacent"].iloc[0]), color=LAYOUT_STYLE["perfile"][0],
                                   linestyle="--", linewidth=1.5, label="one file per field, full random order")
            _ax_style(axes[0][j], f"{ds}: throughput vs shuffle buffer (local, 4 workers)", "samples/s")
            axes[0][j].set_ylim(bottom=0)
            _ax_style(axes[1][j], f"{ds}: batch mixing", "adjacent in-batch pairs\nfrom the same drive/episode")
            axes[1][j].set_xlabel("shuffle buffer (samples per worker)", fontsize=9)
            axes[1][j].set_ylim(0, 1.05)
        axes[0][0].legend(fontsize=8, frameon=False)
        axes[1][0].legend(fontsize=8, frameon=False)
        fig.tight_layout()
        p = PLOTS / "shuffle_buffer.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        out.append(p.name)
    gp = s[s["study"] == "gpu"]
    if len(gp):
        fig, ax = plt.subplots(figsize=(7, 3.2))
        labels, vals, lo, hi = [], [], [], []
        for _, r in gp.iterrows():
            labels.append("iterate only (CPU)" if r["mode"] == "cpu_only" else
                          f"GPU step, pin_memory={r['pin']}, AMP={r['amp']}")
            vals.append(r["sps_median"])
            lo.append(r["sps_median"] - r["sps_min"])
            hi.append(r["sps_max"] - r["sps_median"])
        ax.barh(labels, vals, xerr=[lo, hi], color="#257de0", height=0.5, capsize=3)
        _ax_style(ax, "KITTI WebDataset medium shards, local, 4 workers, batch 8", "")
        ax.grid(axis="x", color="#e6e6e6")
        ax.set_xlabel("samples/s (median, min-max)", fontsize=9)
        fig.tight_layout()
        p = PLOTS / "gpu_step.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        out.append(p.name)
    return out


def main() -> None:
    df = load()
    s = summarise(df)
    s.to_csv(RES / "throughput_summary.csv", index=False)
    names = plots(s)
    print(f"{len(df)} runs, {len(s)} configs; plots: {names}")


if __name__ == "__main__":
    main()
