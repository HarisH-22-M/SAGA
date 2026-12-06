"""Experiment 3: Provider Throughput and Fault Tolerance Under Concurrency.

Benchmarks the existing MongoDB-backed SAGA Provider under increasing concurrent
client workloads (default: 1, 5, 10, 20, 50 concurrent clients) using real mTLS
requests to ``POST /access`` (OTK issuance) or ``POST /register_agent``.

Records per-request nanosecond latency, HTTP status codes, success/failure counts,
aggregate requests/sec, and CPU/memory utilization via psutil.
"""

from __future__ import annotations

import argparse
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

import requests

from experiments.scripts.benchmark_utils import (
    BenchmarkCSVWriter,
    ResourceSampler,
    compute_latency_stats,
    file_timestamp,
    load_benchmark_config,
    measure_time_ns,
    preflight_check,
    resolve_path,
    setup_experiment_logger,
    utc_timestamp_iso,
)
from experiments.scripts.plot_results import summarize_and_plot_experiment3
from experiments.scripts.saga_client import (
    LocalSAGAServices,
    cleanup_benchmark_records,
    provision_benchmark_agent,
)


def _worker_access_loop(
    worker_id: int,
    concurrency: int,
    requests_per_client: int,
    barrier: threading.Barrier,
    provider_endpoint: str,
    ca_cert_path: str,
    init_cert_tuple: tuple[str, str],
    i_aid: str,
    t_aid: str,
    timeout: float,
) -> List[Dict[str, Any]]:
    """Execute ``requests_per_client`` sequential POST /access calls per worker."""
    session = requests.Session()
    session.trust_env = False
    url = f"{provider_endpoint}/access"
    payload = {"i_aid": i_aid, "t_aid": t_aid}

    results: List[Dict[str, Any]] = []
    barrier.wait(timeout=30.0)

    for req_idx in range(1, requests_per_client + 1):
        status_code = 0
        success = False
        error_msg = ""
        with measure_time_ns() as t:
            try:
                resp = session.post(
                    url,
                    json=payload,
                    verify=ca_cert_path,
                    cert=init_cert_tuple,
                    timeout=timeout,
                )
                status_code = resp.status_code
                if status_code == 200:
                    data = resp.json()
                    if isinstance(data, dict) and data.get("one_time_keys"):
                        success = True
                    else:
                        error_msg = "Invalid /access JSON payload (missing one_time_keys)"
                else:
                    error_msg = f"HTTP {status_code}: {resp.text[:200]}"
            except Exception as exc:
                status_code = 0
                error_msg = str(exc)

        results.append(
            {
                "worker_id": worker_id,
                "request_index": req_idx,
                "timestamp": utc_timestamp_iso(),
                "latency_ms": round(t.elapsed_ms, 4),
                "success": success,
                "status_code": status_code,
                "error_message": error_msg,
            }
        )

    session.close()
    return results


def run_concurrency_level(
    concurrency: int,
    requests_per_client: int,
    provider_endpoint: str,
    ca_cert_path: str,
    init_cert_tuple: tuple[str, str],
    i_aid: str,
    t_aid: str,
    timeout: float,
    sampler: ResourceSampler,
) -> Dict[str, Any]:
    """Run one concurrency level across ``concurrency`` synchronized client threads."""
    barrier = threading.Barrier(concurrency)
    all_records: List[Dict[str, Any]] = []

    wall_start_ns = time.perf_counter_ns()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [
            pool.submit(
                _worker_access_loop,
                wid,
                concurrency,
                requests_per_client,
                barrier,
                provider_endpoint,
                ca_cert_path,
                init_cert_tuple,
                i_aid,
                t_aid,
                timeout,
            )
            for wid in range(1, concurrency + 1)
        ]
        for fut in as_completed(futures):
            all_records.extend(fut.result())
    wall_duration_sec = max(1e-9, (time.perf_counter_ns() - wall_start_ns) / 1_000_000_000.0)

    snap = sampler.snapshot()
    succ = [r for r in all_records if r["success"]]
    fail = [r for r in all_records if not r["success"]]
    rps = len(succ) / wall_duration_sec
    stats = compute_latency_stats([r["latency_ms"] for r in succ])

    return {
        "records": all_records,
        "wall_duration_sec": wall_duration_sec,
        "rps": rps,
        "success_count": len(succ),
        "failure_count": len(fail),
        "stats": stats,
        "snapshot": snap,
    }


def run_experiment3(
    config_path: Optional[str] = None,
    concurrency_levels: Optional[List[int]] = None,
    requests_per_client: Optional[int] = None,
    warmup_requests: Optional[int] = None,
    auto_start_services: bool = False,
    keep_test_data: bool = False,
    generate_plot: bool = True,
) -> Dict[str, Any]:
    """Execute Experiment 3 across increasing concurrent client counts."""
    cfg = load_benchmark_config(config_path)
    exp_cfg = cfg["experiment3"]
    saga_cfg = cfg["saga"]
    paths_cfg = cfg["paths"]

    conc_list = concurrency_levels or [int(c) for c in exp_cfg["concurrency_levels"]]
    reqs_per_client = int(
        requests_per_client if requests_per_client is not None else exp_cfg["requests_per_client"]
    )
    n_warmup = int(warmup_requests if warmup_requests is not None else exp_cfg.get("warmup_requests", 5))
    timeout = float(saga_cfg.get("request_timeout_sec", 15.0))

    logger = setup_experiment_logger("experiment3", paths_cfg["logs_dir"])
    sampler = ResourceSampler()

    run_tag = file_timestamp()
    short_id = uuid.uuid4().hex[:8]
    uid_prefix = f"b3_{short_id}"
    cred_dir = resolve_path(paths_cfg["bench_credentials_dir"]) / run_tag
    ca_cert_path = str(resolve_path(saga_cfg["ca_cert_path"]))
    provider_endpoint = saga_cfg["provider_endpoint"].rstrip("/")

    total_otks_needed = sum(c * reqs_per_client for c in conc_list) + n_warmup
    otk_pool = max(int(exp_cfg.get("target_otk_pool", 2000)), total_otks_needed + 100)

    csv_writer = BenchmarkCSVWriter(
        experiment_name=exp_cfg["name"],
        raw_dir=paths_cfg["raw_results_dir"],
        extra_columns=[
            "operation",
            "concurrency",
            "worker_id",
            "request_index",
            "wall_duration_sec",
            "rps",
            "system_cpu_percent",
            "process_cpu_percent",
            "process_rss_mb",
            "provider_cpu_percent",
            "provider_rss_mb",
            "error_message",
        ],
    )

    logger.info(
        "Starting Experiment 3 (MongoDB Provider): concurrency=%s, reqs/client=%d, warmup=%d, OTK pool=%d",
        conc_list,
        reqs_per_client,
        n_warmup,
        otk_pool,
    )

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

            init_cert_tuple = (
                str(init_info["workdir"] / "agent.crt"),
                str(init_info["workdir"] / "agent.key"),
            )
            # Save agent cert/key files in init workdir using saga.common.crypto
            import base64
            import saga.common.crypto as sc

            sk_a = sc.bytesToPrivateEd25519Key(
                base64.b64decode(init_info["material"]["secret_signing_key"])
            )
            agent_cert = sc.bytesToX509Certificate(
                base64.b64decode(init_info["material"]["agent_cert"])
            )
            sc.save_ed25519_keys(str(init_info["workdir"] / "agent"), sk_a, agent_cert.public_key())
            sc.save_x509_certificate(str(init_info["workdir"] / "agent"), agent_cert)

            pre_mtls = preflight_check(
                cfg,
                require_mongo=False,
                require_ca=False,
                require_provider=True,
                client_cert=init_cert_tuple,
            )
            if pre_mtls["errors"]:
                raise RuntimeError("Provider mTLS check failed: " + "; ".join(pre_mtls["errors"]))

            # Warmup sequential requests (not recorded in CSV)
            if n_warmup > 0:
                logger.info("Running %d warmup /access requests...", n_warmup)
                run_concurrency_level(
                    concurrency=1,
                    requests_per_client=n_warmup,
                    provider_endpoint=provider_endpoint,
                    ca_cert_path=ca_cert_path,
                    init_cert_tuple=init_cert_tuple,
                    i_aid=init_info["aid"],
                    t_aid=target_info["aid"],
                    timeout=timeout,
                    sampler=sampler,
                )

            # Concurrency sweep
            for conc in conc_list:
                level_res = run_concurrency_level(
                    concurrency=conc,
                    requests_per_client=reqs_per_client,
                    provider_endpoint=provider_endpoint,
                    ca_cert_path=ca_cert_path,
                    init_cert_tuple=init_cert_tuple,
                    i_aid=init_info["aid"],
                    t_aid=target_info["aid"],
                    timeout=timeout,
                    sampler=sampler,
                )
                snap = level_res["snapshot"]
                wall_sec = level_res["wall_duration_sec"]
                rps = level_res["rps"]

                for rec in level_res["records"]:
                    csv_writer.record(
                        {
                            "experiment": exp_cfg["name"],
                            "parameter": f"clients={conc}",
                            "run": rec["request_index"],
                            "timestamp": rec["timestamp"],
                            "latency_ms": rec["latency_ms"],
                            "success": rec["success"],
                            "status_code": rec["status_code"],
                            "operation": "POST /access",
                            "concurrency": conc,
                            "worker_id": rec["worker_id"],
                            "request_index": rec["request_index"],
                            "wall_duration_sec": round(wall_sec, 6),
                            "rps": round(rps, 4),
                            "system_cpu_percent": snap.system_cpu_percent,
                            "process_cpu_percent": snap.process_cpu_percent,
                            "process_rss_mb": snap.process_rss_mb,
                            "provider_cpu_percent": snap.provider_cpu_percent,
                            "provider_rss_mb": snap.provider_rss_mb,
                            "error_message": rec["error_message"],
                        }
                    )

                st = level_res["stats"]
                logger.info(
                    "Concurrency=%d: RPS=%.2f req/s, ok=%d, fail=%d, mean=%.2f ms, p95=%.2f ms, p99=%.2f ms, cpu=%.1f%%, prov_rss=%s MB",
                    conc,
                    rps,
                    level_res["success_count"],
                    level_res["failure_count"],
                    st["mean"],
                    st["p95"],
                    st["p99"],
                    snap.system_cpu_percent,
                    snap.provider_rss_mb,
                )
        finally:
            if not keep_test_data:
                cleanup_info = cleanup_benchmark_records(
                    saga_cfg["mongo_uri"],
                    uid_prefix=uid_prefix,
                    cred_dir=cred_dir,
                )
                logger.info("Cleaned up benchmark records: %s", cleanup_info)

    result: Dict[str, Any] = {"raw_csv": csv_writer.output_path}
    if generate_plot:
        outputs = summarize_and_plot_experiment3(
            csv_path=csv_writer.output_path,
            processed_dir=resolve_path(paths_cfg["processed_results_dir"]),
            graphs_dir=resolve_path(paths_cfg["graphs_dir"]),
        )
        result.update(outputs)
        logger.info("Generated summary=%s and graph=%s", outputs["summary_csv"], outputs["graph_png"])

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run SAGA Experiment 3: Provider throughput & concurrency."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to benchmark_config.yaml")
    parser.add_argument(
        "--concurrency",
        type=str,
        default=None,
        help="Comma-separated concurrency levels (e.g. 1,5,10,20,50)",
    )
    parser.add_argument("--requests-per-client", type=int, default=None, help="Requests per worker")
    parser.add_argument("--warmup", type=int, default=None, help="Warm-up requests")
    parser.add_argument(
        "--auto-start-services",
        action="store_true",
        help="Automatically start local CA and Provider if not already running.",
    )
    parser.add_argument(
        "--keep-test-data",
        action="store_true",
        help="Keep bench_* test users/agents in MongoDB after completion.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip generating processed CSV and PNG graph.",
    )
    args = parser.parse_args()

    conc_list = (
        [int(item.strip()) for item in args.concurrency.split(",") if item.strip()]
        if args.concurrency
        else None
    )

    outputs = run_experiment3(
        config_path=args.config,
        concurrency_levels=conc_list,
        requests_per_client=args.requests_per_client,
        warmup_requests=args.warmup,
        auto_start_services=args.auto_start_services,
        keep_test_data=args.keep_test_data,
        generate_plot=not args.no_plot,
    )
    print("Experiment 3 completed:", outputs)


if __name__ == "__main__":
    main()

