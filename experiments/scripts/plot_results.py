"""Reusable CSV validator, summary aggregator, and 300-DPI graph generator.

Reads actual raw CSV measurement files produced by experiments 1-4, validates
their schemas, writes processed summary CSVs, and renders publication-grade PNGs.
Never generates or falls back to illustrative/hardcoded data.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.scripts.benchmark_utils import (
    compute_latency_stats,
    file_timestamp,
    load_benchmark_config,
    resolve_path,
)


REQUIRED_BASE_COLUMNS = {
    "experiment",
    "parameter",
    "run",
    "timestamp",
    "latency_ms",
    "success",
    "status_code",
}


def find_latest_raw_csv(raw_dir: Path, prefix: str) -> Path:
    """Return the most recent raw CSV file matching ``prefix``."""
    candidates = sorted(
        [p for p in raw_dir.glob(f"{prefix}*.csv") if p.is_file()],
        key=lambda p: p.stat().st_mtime,
    )
    if not candidates:
        raise FileNotFoundError(
            f"No raw CSV files matching '{prefix}*.csv' found in {raw_dir}"
        )
    return candidates[-1]


def load_and_validate_csv(
    csv_path: Path, required_columns: Sequence[str] = ()
) -> pd.DataFrame:
    """Load a raw CSV file and validate its schema and non-emptiness."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"CSV file is empty: {csv_path}")

    needed = set(REQUIRED_BASE_COLUMNS) | set(required_columns)
    missing = sorted(needed - set(df.columns))
    if missing:
        raise ValueError(f"CSV {csv_path} is missing required columns: {missing}")

    # Normalize success boolean column safely
    if df["success"].dtype == object:
        df["success"] = df["success"].astype(str).str.lower().isin(["true", "1", "yes"])
    else:
        df["success"] = df["success"].astype(bool)

    return df


def _apply_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
        }
    )


def summarize_and_plot_experiment1(
    csv_path: Path, processed_dir: Path, graphs_dir: Path
) -> Dict[str, Path]:
    """Validate Experiment 1 CSV, save processed summary, and plot Qmax vs overhead."""
    df = load_and_validate_csv(
        csv_path,
        required_columns=(
            "qmax",
            "token_gen_ms",
            "auth_ms",
            "provider_comm_ms",
            "protocol_overhead_ms",
            "provider_requests",
        ),
    )

    numeric_cols = [
        "qmax",
        "latency_ms",
        "token_gen_ms",
        "auth_ms",
        "provider_comm_ms",
        "protocol_overhead_ms",
        "provider_requests",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    valid_df = df[df["success"]].copy()
    if valid_df.empty:
        raise ValueError("Experiment 1 CSV contains zero successful runs to plot.")

    summary_rows: List[Dict[str, float]] = []
    for qmax_val, group in valid_df.groupby("qmax"):
        all_group = df[df["qmax"] == qmax_val]
        overhead_stats = compute_latency_stats(group["protocol_overhead_ms"].dropna().tolist())
        token_stats = compute_latency_stats(group["token_gen_ms"].dropna().tolist())
        auth_stats = compute_latency_stats(group["auth_ms"].dropna().tolist())
        prov_stats = compute_latency_stats(group["provider_comm_ms"].dropna().tolist())

        summary_rows.append(
            {
                "qmax": int(qmax_val),
                "total_runs": int(len(all_group)),
                "success_runs": int(len(group)),
                "failed_runs": int(len(all_group) - len(group)),
                "mean_protocol_overhead_ms": overhead_stats["mean"],
                "median_protocol_overhead_ms": overhead_stats["median"],
                "std_protocol_overhead_ms": overhead_stats["std"],
                "p95_protocol_overhead_ms": overhead_stats["p95"],
                "p99_protocol_overhead_ms": overhead_stats["p99"],
                "mean_token_gen_ms": token_stats["mean"],
                "mean_auth_ms": auth_stats["mean"],
                "mean_provider_comm_ms": prov_stats["mean"],
                "mean_provider_requests": float(group["provider_requests"].mean()),
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values("qmax").reset_index(drop=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)

    summary_path = processed_dir / f"experiment1_summary_{file_timestamp()}.csv"
    summary_df.to_csv(summary_path, index=False)

    _apply_plot_style()
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    x_pos = np.arange(len(summary_df))
    x_labels = [str(int(q)) for q in summary_df["qmax"]]

    ax.errorbar(
        x_pos,
        summary_df["mean_protocol_overhead_ms"],
        yerr=summary_df["std_protocol_overhead_ms"],
        marker="o",
        linewidth=2.2,
        capsize=5,
        color="#1f4e79",
        ecolor="#4a7ebb",
        label="Total Protocol Overhead (mean ± SD)",
    )
    ax.plot(
        x_pos,
        summary_df["mean_provider_comm_ms"],
        marker="s",
        linestyle="--",
        linewidth=1.6,
        color="#c0504d",
        label="Provider Communication Time (mean)",
    )
    ax.plot(
        x_pos,
        summary_df["mean_auth_ms"],
        marker="^",
        linestyle=":",
        linewidth=1.6,
        color="#4f81bd",
        label="Authorization Handshake Time (mean)",
    )

    for idx, row in summary_df.iterrows():
        reqs = row["mean_provider_requests"]
        req_unit = "req" if round(reqs) == 1 else "reqs"
        ax.annotate(
            f"{row['mean_protocol_overhead_ms']:.1f} ms\n({reqs:.0f} {req_unit})",
            (
                x_pos[idx],
                row["mean_protocol_overhead_ms"] + row["std_protocol_overhead_ms"],
            ),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
            color="#1f4e79",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("Token Quota ($Q_{max}$)")
    ax.set_ylabel("Measured Protocol Overhead (ms)")
    ax.set_title("Experiment 1: Token Quota ($Q_{max}$) vs. SAGA Protocol Overhead")
    y_top = (summary_df["mean_protocol_overhead_ms"] + summary_df["std_protocol_overhead_ms"]).max()
    ax.set_ylim(bottom=0, top=float(y_top) * 1.18 if pd.notna(y_top) else None)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()

    graph_path = graphs_dir / "experiment1_token_overhead.png"
    fig.savefig(graph_path, dpi=300)
    plt.close(fig)

    return {"summary_csv": summary_path, "graph_png": graph_path}


def summarize_and_plot_experiment2(
    csv_path: Path, processed_dir: Path, graphs_dir: Path
) -> Dict[str, Path]:
    """Validate Experiment 2 CSV, save processed summary, and plot task completion comparison."""
    df = load_and_validate_csv(
        csv_path,
        required_columns=(
            "configuration",
            "llm_mode",
            "llm_ms",
            "network_ms",
            "saga_auth_ms",
            "total_task_ms",
        ),
    )

    for col in ["llm_ms", "network_ms", "saga_auth_ms", "total_task_ms"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    valid_df = df[df["success"]].copy()
    if valid_df.empty:
        raise ValueError("Experiment 2 CSV contains zero successful runs to plot.")

    llm_modes = sorted(valid_df["llm_mode"].astype(str).unique().tolist())
    mode_label = ", ".join(llm_modes)

    summary_rows: List[Dict[str, object]] = []
    for cfg_name, group in valid_df.groupby("configuration"):
        all_group = df[df["configuration"] == cfg_name]
        total_stats = compute_latency_stats(group["total_task_ms"].dropna().tolist())
        llm_stats = compute_latency_stats(group["llm_ms"].dropna().tolist())
        net_stats = compute_latency_stats(group["network_ms"].dropna().tolist())
        auth_stats = compute_latency_stats(group["saga_auth_ms"].dropna().tolist())

        summary_rows.append(
            {
                "configuration": cfg_name,
                "llm_mode": mode_label,
                "total_runs": int(len(all_group)),
                "success_runs": int(len(group)),
                "failed_runs": int(len(all_group) - len(group)),
                "mean_total_task_ms": total_stats["mean"],
                "median_total_task_ms": total_stats["median"],
                "std_total_task_ms": total_stats["std"],
                "p95_total_task_ms": total_stats["p95"],
                "p99_total_task_ms": total_stats["p99"],
                "mean_llm_ms": llm_stats["mean"],
                "mean_network_ms": net_stats["mean"],
                "mean_saga_auth_ms": auth_stats["mean"],
            }
        )

    order_map = {"baseline_no_saga": 0, "saga_enabled": 1}
    summary_df = pd.DataFrame(summary_rows)
    summary_df["_order"] = summary_df["configuration"].map(lambda c: order_map.get(c, 99))
    summary_df = summary_df.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)

    processed_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)
    summary_path = processed_dir / f"experiment2_summary_{file_timestamp()}.csv"
    summary_df.to_csv(summary_path, index=False)

    _apply_plot_style()
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    x = np.arange(len(summary_df))
    bar_width = 0.48

    label_map = {
        "baseline_no_saga": "Baseline (Without SAGA)",
        "saga_enabled": "With SAGA Authorization",
    }
    x_labels = [label_map.get(c, c) for c in summary_df["configuration"]]

    llm_vals = summary_df["mean_llm_ms"].values
    net_vals = summary_df["mean_network_ms"].values
    auth_vals = summary_df["mean_saga_auth_ms"].values
    total_vals = summary_df["mean_total_task_ms"].values
    total_std = summary_df["std_total_task_ms"].values

    ax.bar(x, llm_vals, width=bar_width, label="LLM Processing Time", color="#5b9bd5")
    ax.bar(
        x,
        net_vals,
        width=bar_width,
        bottom=llm_vals,
        label="Network Communication Time",
        color="#70ad47",
    )
    ax.bar(
        x,
        auth_vals,
        width=bar_width,
        bottom=llm_vals + net_vals,
        label="SAGA Authorization Time",
        color="#ed7d31",
    )
    ax.errorbar(
        x,
        total_vals,
        yerr=total_std,
        fmt="none",
        ecolor="#222222",
        capsize=6,
        linewidth=1.5,
        label="Total Completion Time (SD)",
    )

    for idx, total in enumerate(total_vals):
        ax.annotate(
            f"{total:.2f} ms\n(±{total_std[idx]:.2f})",
            (x[idx], total + total_std[idx]),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Task Completion Time (ms)")
    ax.set_title(
        f"Experiment 2: Task Completion Time (Raj <-> Emma, LLM mode: {mode_label})"
    )
    ax.set_ylim(bottom=0, top=max(total_vals + total_std) * 1.25 if len(total_vals) else 10)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()

    graph_path = graphs_dir / "experiment2_task_completion.png"
    fig.savefig(graph_path, dpi=300)
    plt.close(fig)

    return {"summary_csv": summary_path, "graph_png": graph_path}


def summarize_and_plot_experiment3(
    csv_path: Path, processed_dir: Path, graphs_dir: Path
) -> Dict[str, Path]:
    """Validate Experiment 3 CSV, save processed summary, and plot concurrency vs throughput."""
    df = load_and_validate_csv(
        csv_path,
        required_columns=(
            "concurrency",
            "wall_duration_sec",
            "rps",
        ),
    )

    for col in ["concurrency", "latency_ms", "wall_duration_sec", "rps"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    summary_rows: List[Dict[str, object]] = []
    for conc, group in df.groupby("concurrency"):
        succ = group[group["success"]]
        lat_stats = compute_latency_stats(succ["latency_ms"].dropna().tolist())
        wall_sec = float(group["wall_duration_sec"].max())
        measured_rps = float(len(succ) / wall_sec) if wall_sec > 0 else 0.0

        summary_rows.append(
            {
                "concurrency": int(conc),
                "total_requests": int(len(group)),
                "success_count": int(len(succ)),
                "failure_count": int(len(group) - len(succ)),
                "wall_duration_sec": wall_sec,
                "measured_rps": measured_rps,
                "mean_latency_ms": lat_stats["mean"],
                "median_latency_ms": lat_stats["median"],
                "std_latency_ms": lat_stats["std"],
                "p95_latency_ms": lat_stats["p95"],
                "p99_latency_ms": lat_stats["p99"],
                "mean_cpu_percent": float(group["system_cpu_percent"].mean())
                if "system_cpu_percent" in group.columns
                else float("nan"),
                "mean_provider_rss_mb": float(group["provider_rss_mb"].mean())
                if "provider_rss_mb" in group.columns
                else float("nan"),
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values("concurrency").reset_index(drop=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)

    summary_path = processed_dir / f"experiment3_summary_{file_timestamp()}.csv"
    summary_df.to_csv(summary_path, index=False)

    _apply_plot_style()
    fig, ax1 = plt.subplots(figsize=(8.8, 5.2))
    x_pos = np.arange(len(summary_df))
    x_labels = [str(int(c)) for c in summary_df["concurrency"]]

    line1 = ax1.plot(
        x_pos,
        summary_df["measured_rps"],
        marker="o",
        linewidth=2.3,
        color="#1f4e79",
        label="Throughput (Requests/sec)",
    )
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_labels)
    ax1.set_xlabel("Concurrent Clients")
    ax1.set_ylabel("Measured Requests per Second (req/s)", color="#1f4e79")
    ax1.tick_params(axis="y", labelcolor="#1f4e79")
    ax1.set_ylim(bottom=0, top=max(summary_df["measured_rps"]) * 1.25 if len(summary_df) else 10)

    for idx, row in summary_df.iterrows():
        ax1.annotate(
            f"{row['measured_rps']:.1f} req/s",
            (x_pos[idx], row["measured_rps"]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
            color="#1f4e79",
        )

    ax2 = ax1.twinx()
    line2 = ax2.plot(
        x_pos,
        summary_df["p95_latency_ms"],
        marker="s",
        linestyle="--",
        linewidth=1.8,
        color="#c0504d",
        label="p95 Latency (ms)",
    )
    ax2.set_ylabel("p95 Latency (ms)", color="#c0504d")
    ax2.tick_params(axis="y", labelcolor="#c0504d")
    ax2.set_ylim(bottom=0)
    ax2.grid(False)

    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper left", frameon=True)
    ax1.set_title("Experiment 3: Provider Throughput & Latency Under Concurrency (MongoDB)")
    fig.tight_layout()

    graph_path = graphs_dir / "experiment3_provider_throughput.png"
    fig.savefig(graph_path, dpi=300)
    plt.close(fig)

    return {"summary_csv": summary_path, "graph_png": graph_path}


def summarize_and_plot_experiment4(
    csv_path: Path, processed_dir: Path, graphs_dir: Path
) -> Dict[str, Path]:
    """Validate Experiment 4 CSV, save processed summary, and plot calculated capacity."""
    df = load_and_validate_csv(
        csv_path,
        required_columns=(
            "token_lifetime_hours",
            "token_lifetime_seconds",
            "otk_throughput_rps",
            "estimated_supported_agents",
        ),
    )

    for col in [
        "token_lifetime_hours",
        "token_lifetime_seconds",
        "otk_throughput_rps",
        "estimated_supported_agents",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    valid_df = df[df["success"]].copy()
    if valid_df.empty:
        raise ValueError("Experiment 4 CSV contains zero valid rows to plot.")

    summary_df = (
        valid_df.groupby("token_lifetime_hours", as_index=False)
        .agg(
            token_lifetime_seconds=("token_lifetime_seconds", "first"),
            otk_throughput_rps=("otk_throughput_rps", "mean"),
            estimated_supported_agents=("estimated_supported_agents", "mean"),
            std_estimated_agents=("estimated_supported_agents", "std"),
        )
        .sort_values("token_lifetime_hours")
        .reset_index(drop=True)
    )
    summary_df["std_estimated_agents"] = summary_df["std_estimated_agents"].fillna(0.0)

    processed_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)
    summary_path = processed_dir / f"experiment4_summary_{file_timestamp()}.csv"
    summary_df.to_csv(summary_path, index=False)

    _apply_plot_style()
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    x_pos = np.arange(len(summary_df))
    x_labels = [f"{int(h)}h" for h in summary_df["token_lifetime_hours"]]

    bars = ax.bar(
        x_pos,
        summary_df["estimated_supported_agents"],
        width=0.52,
        color="#2e75b6",
        edgecolor="#1f4e79",
        label="Calculated Capacity Estimate (OTK req/s × Token Lifetime)",
    )

    for idx, bar in enumerate(bars):
        val = summary_df.loc[idx, "estimated_supported_agents"]
        ax.annotate(
            f"{val:,.0f}",
            (bar.get_x() + bar.get_width() / 2.0, val),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=9,
            fontweight="bold",
        )

    from matplotlib.ticker import FuncFormatter

    tps = float(summary_df["otk_throughput_rps"].iloc[0])
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("Token Lifetime (Hours)")
    ax.set_ylabel("Estimated Supported Agent Capacity (Agents)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{int(y):,}"))
    ax.set_title(
        f"Experiment 4: Calculated Agent Capacity Estimate\n"
        f"(Measured OTK Rate = {tps:.2f} req/s; Calculated Estimate, Not Measured Active Agents)",
        fontsize=10,
    )
    ax.set_ylim(bottom=0, top=max(summary_df["estimated_supported_agents"]) * 1.18)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()

    graph_path = graphs_dir / "experiment4_agent_capacity.png"
    fig.savefig(graph_path, dpi=300)
    plt.close(fig)

    return {"summary_csv": summary_path, "graph_png": graph_path}


EXPERIMENT_PLOTTERS = {
    "experiment1": ("experiment1_token_overhead", summarize_and_plot_experiment1),
    "experiment2": ("experiment2_task_completion", summarize_and_plot_experiment2),
    "experiment3": ("experiment3_provider_throughput", summarize_and_plot_experiment3),
    "experiment4": ("experiment4_agent_capacity", summarize_and_plot_experiment4),
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate 300-DPI evaluation graphs from SAGA experiment raw CSVs."
    )
    parser.add_argument(
        "--experiment",
        choices=["all", "experiment1", "experiment2", "experiment3", "experiment4"],
        default="all",
        help="Which experiment graph to generate (default: all available).",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Optional explicit path to a raw CSV file (only valid with a single --experiment).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to benchmark_config.yaml.",
    )
    args = parser.parse_args()

    cfg = load_benchmark_config(args.config)
    paths_cfg = cfg.get("paths", {})
    raw_dir = resolve_path(paths_cfg.get("raw_results_dir", "experiments/results/raw"))
    processed_dir = resolve_path(
        paths_cfg.get("processed_results_dir", "experiments/results/processed")
    )
    graphs_dir = resolve_path(paths_cfg.get("graphs_dir", "experiments/graphs"))

    if args.csv and args.experiment == "all":
        raise ValueError("--csv can only be specified with a single --experiment.")

    targets = list(EXPERIMENT_PLOTTERS.keys()) if args.experiment == "all" else [args.experiment]
    generated = []
    for key in targets:
        prefix, fn = EXPERIMENT_PLOTTERS[key]
        try:
            csv_path = resolve_path(args.csv) if args.csv else find_latest_raw_csv(raw_dir, prefix)
        except FileNotFoundError as exc:
            if args.experiment == "all":
                print(f"[SKIP] {key}: {exc}")
                continue
            raise
        outputs = fn(csv_path, processed_dir, graphs_dir)
        generated.append((key, outputs))
        print(f"[OK] {key}: summary={outputs['summary_csv']}, graph={outputs['graph_png']}")

    if not generated:
        raise RuntimeError("No experiment raw CSV files found to plot.")


if __name__ == "__main__":
    main()

