"""Experiment 4: Estimated Supported Agent Capacity.

Calculates supported agent capacity from actual measured Provider OTK issuance
throughput (POST /access requests/sec from Experiment 3 or a dedicated live
OTK benchmark) and token lifetimes (1, 6, 12, 24 hours):

    Supported agent capacity = OTK issuance throughput * token lifetime (seconds)

This is a calculated capacity estimate (not a directly measured count of
simultaneously active agents) under explicit assumptions recorded in the output CSV.
"""

from __future__ import annotations

import argparse
import base64
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

import saga.common.crypto as sc

from experiments.benchmarks.experiment3_provider_throughput import run_concurrency_level
from experiments.scripts.benchmark_utils import (
    BenchmarkCSVWriter,
    ResourceSampler,
    file_timestamp,
    load_benchmark_config,
    preflight_check,
    resolve_path,
    setup_experiment_logger,
    utc_timestamp_iso,
)
from experiments.scripts.plot_results import (
    find_latest_raw_csv,
    summarize_and_plot_experiment4,
)
from experiments.scripts.saga_client import (
    LocalSAGAServices,
    cleanup_benchmark_records,
    provision_benchmark_agent,
)


def _measure_throughput_from_exp3_csv(
    raw_csv_path: Path,
    concurrency_filter: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute measured OTK issuance RPS from an actual Experiment 3 raw CSV."""
    df = pd.read_csv(raw_csv_path)
    if df.empty:
        raise ValueError(f"Experiment 3 CSV is empty: {raw_csv_path}")

    if df["success"].dtype == object:
        df["success"] = df["success"].astype(str).str.lower().isin(["true", "1", "yes"])
    else:
        df["success"] = df["success"].astype(bool)

    df["concurrency"] = pd.to_numeric(df["concurrency"], errors="coerce")
    df["wall_duration_sec"] = pd.to_numeric(df["wall_duration_sec"], errors="coerce")

    rps_by_conc: Dict[int, float] = {}
    for conc, grp in df.groupby("concurrency"):
        succ_count = int(grp["success"].sum())
        wall_sec = float(grp["wall_duration_sec"].max())
        if wall_sec > 0 and succ_count > 0:
            rps_by_conc[int(conc)] = succ_count / wall_sec

    if not rps_by_conc:
        raise ValueError(
            f"No successful OTK /access measurements found in Experiment 3 CSV: {raw_csv_path}"
        )

    if concurrency_filter is not None:
        if concurrency_filter not in rps_by_conc:
            raise ValueError(
                f"Concurrency {concurrency_filter} not found in {raw_csv_path} (available: {sorted(rps_by_conc)})"
            )
        chosen_conc = int(concurrency_filter)
        chosen_rps = rps_by_conc[chosen_conc]
        method = f"exp3_concurrency_{chosen_conc}"
    else:
        chosen_conc = max(rps_by_conc, key=lambda c: rps_by_conc[c])
        chosen_rps = rps_by_conc[chosen_conc]
        method = f"exp3_peak_rps_at_concurrency_{chosen_conc}"

    return {
        "otk_throughput_rps": float(chosen_rps),
        "source_concurrency": chosen_conc,
        "source_method": method,
        "source_csv": str(raw_csv_path),
    }


def _run_dedicated_otk_benchmark(
    cfg: Dict[str, Any],
    concurrency: int,
    requests_per_client: int,
    auto_start_services: bool,
    logger,
) -> Dict[str, Any]:
    """Run a live dedicated OTK /access benchmark on the Provider to measure RPS."""
    saga_cfg = cfg["saga"]
    paths_cfg = cfg["paths"]
    timeout = float(saga_cfg.get("request_timeout_sec", 15.0))

    run_tag = file_timestamp()
    uid_prefix = f"b4_{uuid.uuid4().hex[:8]}"
    cred_dir = resolve_path(paths_cfg["bench_credentials_dir"]) / run_tag
    ca_cert_path = str(resolve_path(saga_cfg["ca_cert_path"]))
    provider_endpoint = saga_cfg["provider_endpoint"].rstrip("/")
    otk_pool = concurrency * requests_per_client + 50
    sampler = ResourceSampler()

    with LocalSAGAServices(cfg, auto_start=auto_start_services, logger=logger):
        pre = preflight_check(cfg, require_mongo=True, require_ca=True, require_provider=True)
        if pre["errors"]:
            raise RuntimeError("Preflight check failed: " + "; ".join(pre["errors"]))

        try:
            target_info = provision_benchmark_agent(
                uid=f"{uid_prefix}_t@b.test",
                password="bench-password",
                agent_name="rx",
                base_dir=cred_dir / "target",
                provider_endpoint=provider_endpoint,
                ca_cert_path=ca_cert_path,
                num_one_time_keys=otk_pool,
                budget=otk_pool + 1000,
                timeout=timeout,
            )
            init_info = provision_benchmark_agent(
                uid=f"{uid_prefix}_i@b.test",
                password="bench-password",
                agent_name="tx",
                base_dir=cred_dir / "init",
                provider_endpoint=provider_endpoint,
                ca_cert_path=ca_cert_path,
                num_one_time_keys=10,
                budget=100,
                timeout=timeout,
            )
            sk_a = sc.bytesToPrivateEd25519Key(
                base64.b64decode(init_info["material"]["secret_signing_key"])
            )
            agent_cert = sc.bytesToX509Certificate(
                base64.b64decode(init_info["material"]["agent_cert"])
            )
            sc.save_ed25519_keys(str(init_info["workdir"] / "agent"), sk_a, agent_cert.public_key())
            sc.save_x509_certificate(str(init_info["workdir"] / "agent"), agent_cert)

            init_cert_tuple = (
                str(init_info["workdir"] / "agent.crt"),
                str(init_info["workdir"] / "agent.key"),
            )
            res = run_concurrency_level(
                concurrency=concurrency,
                requests_per_client=requests_per_client,
                provider_endpoint=provider_endpoint,
                ca_cert_path=ca_cert_path,
                init_cert_tuple=init_cert_tuple,
                i_aid=init_info["aid"],
                t_aid=target_info["aid"],
                timeout=timeout,
                sampler=sampler,
            )
            if res["success_count"] == 0:
                raise RuntimeError("Dedicated OTK benchmark produced 0 successful requests.")
            return {
                "otk_throughput_rps": float(res["rps"]),
                "source_concurrency": concurrency,
                "source_method": f"dedicated_otk_benchmark_c{concurrency}",
                "source_csv": "live_dedicated_benchmark",
            }
        finally:
            cleanup_benchmark_records(
                saga_cfg["mongo_uri"],
                uid_prefix=uid_prefix,
                cred_dir=cred_dir,
            )


def run_experiment4(
    config_path: Optional[str] = None,
    exp3_csv: Optional[str] = None,
    concurrency_filter: Optional[int] = None,
    dedicated_benchmark: bool = False,
    auto_start_services: bool = False,
    generate_plot: bool = True,
) -> Dict[str, Any]:
    """Execute Experiment 4 capacity estimation and generate graph."""
    cfg = load_benchmark_config(config_path)
    exp_cfg = cfg["experiment4"]
    paths_cfg = cfg["paths"]

    raw_dir = resolve_path(paths_cfg["raw_results_dir"])
    logger = setup_experiment_logger("experiment4", paths_cfg["logs_dir"])

    lifetimes_hours = [int(h) for h in exp_cfg["token_lifetimes_hours"]]

    if dedicated_benchmark:
        conc = int(concurrency_filter or exp_cfg.get("dedicated_concurrency", 10))
        reqs = int(exp_cfg.get("dedicated_requests_per_client", 20))
        logger.info("Running dedicated OTK benchmark (concurrency=%d, reqs/client=%d)...", conc, reqs)
        tput_info = _run_dedicated_otk_benchmark(cfg, conc, reqs, auto_start_services, logger)
    else:
        if exp3_csv:
            src_csv = resolve_path(exp3_csv)
        else:
            try:
                src_csv = find_latest_raw_csv(raw_dir, cfg["experiment3"]["name"])
            except FileNotFoundError:
                conc = int(concurrency_filter or exp_cfg.get("dedicated_concurrency", 10))
                reqs = int(exp_cfg.get("dedicated_requests_per_client", 20))
                logger.info(
                    "No Experiment 3 CSV found; running dedicated OTK benchmark (concurrency=%d)...",
                    conc,
                )
                tput_info = _run_dedicated_otk_benchmark(
                    cfg, conc, reqs, auto_start_services, logger
                )
                src_csv = None

        if src_csv is not None:
            tput_info = _measure_throughput_from_exp3_csv(src_csv, concurrency_filter=concurrency_filter)

    rps = tput_info["otk_throughput_rps"]
    logger.info(
        "Using measured OTK issuance throughput = %.4f req/s (%s from %s)",
        rps,
        tput_info["source_method"],
        tput_info["source_csv"],
    )

    csv_writer = BenchmarkCSVWriter(
        experiment_name=exp_cfg["name"],
        raw_dir=raw_dir,
        extra_columns=[
            "token_lifetime_hours",
            "token_lifetime_seconds",
            "otk_throughput_rps",
            "estimated_supported_agents",
            "measurement_type",
            "source_method",
            "source_concurrency",
            "source_csv",
            "assumption_otks_per_agent_per_lifetime",
            "assumption_sustainable_issuance",
        ],
    )

    for idx, hours in enumerate(lifetimes_hours, start=1):
        lifetime_sec = hours * 3600
        estimated_agents = rps * lifetime_sec
        csv_writer.record(
            {
                "experiment": exp_cfg["name"],
                "parameter": f"lifetime={hours}h",
                "run": idx,
                "timestamp": utc_timestamp_iso(),
                "latency_ms": round(1000.0 / rps, 4),
                "success": True,
                "status_code": 200,
                "token_lifetime_hours": hours,
                "token_lifetime_seconds": lifetime_sec,
                "otk_throughput_rps": round(rps, 4),
                "estimated_supported_agents": round(estimated_agents, 2),
                "measurement_type": "calculated_capacity_estimate",
                "source_method": tput_info["source_method"],
                "source_concurrency": tput_info["source_concurrency"],
                "source_csv": tput_info["source_csv"],
                "assumption_otks_per_agent_per_lifetime": 1,
                "assumption_sustainable_issuance": True,
            }
        )
        logger.info(
            "Lifetime=%dh (%ds) -> Estimated supported agent capacity = %s agents (calculated estimate)",
            hours,
            lifetime_sec,
            f"{estimated_agents:,.0f}",
        )

    result: Dict[str, Any] = {"raw_csv": csv_writer.output_path}
    if generate_plot:
        outputs = summarize_and_plot_experiment4(
            csv_path=csv_writer.output_path,
            processed_dir=resolve_path(paths_cfg["processed_results_dir"]),
            graphs_dir=resolve_path(paths_cfg["graphs_dir"]),
        )
        result.update(outputs)
        logger.info("Generated summary=%s and graph=%s", outputs["summary_csv"], outputs["graph_png"])

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run SAGA Experiment 4: Estimated supported agent capacity."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to benchmark_config.yaml")
    parser.add_argument(
        "--exp3-csv",
        type=str,
        default=None,
        help="Optional explicit Experiment 3 raw CSV path.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Select specific concurrency level from Experiment 3 (default: peak measured RPS).",
    )
    parser.add_argument(
        "--dedicated-benchmark",
        action="store_true",
        help="Run a fresh live OTK /access benchmark instead of reusing Experiment 3 CSV.",
    )
    parser.add_argument(
        "--auto-start-services",
        action="store_true",
        help="Automatically start local CA and Provider if needed for dedicated benchmark.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip generating processed CSV and PNG graph.",
    )
    args = parser.parse_args()

    outputs = run_experiment4(
        config_path=args.config,
        exp3_csv=args.exp3_csv,
        concurrency_filter=args.concurrency,
        dedicated_benchmark=args.dedicated_benchmark,
        auto_start_services=args.auto_start_services,
        generate_plot=not args.no_plot,
    )
    print("Experiment 4 completed:", outputs)


if __name__ == "__main__":
    main()
