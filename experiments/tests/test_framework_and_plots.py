"""Automated unit tests for the SAGA benchmarking framework and plotting pipeline."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import pytest

from experiments.benchmarks.experiment4_agent_capacity import _measure_throughput_from_exp3_csv
from experiments.scripts.benchmark_utils import (
    BenchmarkCSVWriter,
    ResourceSampler,
    compute_latency_stats,
    measure_time_ns,
    redact_secrets,
    summarize_records,
)
from experiments.scripts.plot_results import (
    load_and_validate_csv,
    summarize_and_plot_experiment1,
    summarize_and_plot_experiment2,
    summarize_and_plot_experiment3,
    summarize_and_plot_experiment4,
)


def test_measure_time_ns_monotonic():
    with measure_time_ns() as t:
        time.sleep(0.01)
    assert t.elapsed_ns > 0
    assert t.elapsed_ms >= 5.0


def test_compute_latency_stats():
    stats = compute_latency_stats([10.0, 20.0, 30.0, 40.0, 50.0])
    assert stats["count"] == 5
    assert stats["mean"] == pytest.approx(30.0)
    assert stats["median"] == pytest.approx(30.0)
    assert stats["min"] == pytest.approx(10.0)
    assert stats["max"] == pytest.approx(50.0)
    assert stats["p95"] >= 45.0
    assert stats["p99"] >= 48.0


def test_redact_secrets():
    text = "Error with key AQ.DummyTestKeyForRedactionUnitTest123456 failed"
    redacted = redact_secrets(text)
    assert "AQ." not in redacted
    assert "[REDACTED]" in redacted


def test_csv_writer_unique_files_and_failure_recording(tmp_path: Path):
    w1 = BenchmarkCSVWriter("test_exp", raw_dir=tmp_path, extra_columns=["error_message"])
    w1.record(
        {
            "parameter": "p=1",
            "run": 1,
            "latency_ms": 12.5,
            "success": True,
            "status_code": 200,
            "error_message": "",
        }
    )
    w1.record(
        {
            "parameter": "p=1",
            "run": 2,
            "latency_ms": 3.2,
            "success": False,
            "status_code": 500,
            "error_message": "Internal error with AQ.SecretTokenValue123456",
        }
    )

    time.sleep(0.002)
    w2 = BenchmarkCSVWriter("test_exp", raw_dir=tmp_path, extra_columns=["error_message"])
    w2.record(
        {
            "parameter": "p=2",
            "run": 1,
            "latency_ms": 15.0,
            "success": True,
            "status_code": 200,
            "error_message": "",
        }
    )

    assert w1.output_path != w2.output_path
    df1 = pd.read_csv(w1.output_path)
    assert len(df1) == 2
    assert bool(df1.loc[1, "success"]) is False
    assert "SecretTokenValue" not in str(df1.loc[1, "error_message"])

    summary = summarize_records(w1.to_dataframe().to_dict("records"))
    assert summary["total_requests"] == 2
    assert summary["success_count"] == 1
    assert summary["failure_count"] == 1


def test_resource_sampler_snapshot():
    sampler = ResourceSampler()
    snap = sampler.snapshot()
    assert snap.process_rss_mb > 0
    assert snap.system_cpu_percent >= 0.0


def test_csv_validation_rejects_missing_columns(tmp_path: Path):
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame([{"foo": 1, "bar": 2}]).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_and_validate_csv(bad_csv)


def test_plotters_generate_summary_and_300dpi_pngs(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    graphs_dir = tmp_path / "graphs"
    raw_dir.mkdir()

    # Experiment 1 fixture
    exp1_csv = raw_dir / "exp1.csv"
    pd.DataFrame(
        [
            {
                "experiment": "experiment1_token_overhead",
                "parameter": "Qmax=1",
                "run": 1,
                "timestamp": "2026-12-06T00:00:00Z",
                "latency_ms": 100.0,
                "success": True,
                "status_code": 200,
                "qmax": 1,
                "token_gen_ms": 1.0,
                "auth_ms": 70.0,
                "provider_comm_ms": 30.0,
                "protocol_overhead_ms": 100.0,
                "provider_requests": 10,
            },
            {
                "experiment": "experiment1_token_overhead",
                "parameter": "Qmax=10",
                "run": 1,
                "timestamp": "2026-12-06T00:00:01Z",
                "latency_ms": 20.0,
                "success": True,
                "status_code": 200,
                "qmax": 10,
                "token_gen_ms": 0.2,
                "auth_ms": 14.0,
                "provider_comm_ms": 6.0,
                "protocol_overhead_ms": 20.0,
                "provider_requests": 1,
            },
        ]
    ).to_csv(exp1_csv, index=False)
    out1 = summarize_and_plot_experiment1(exp1_csv, proc_dir, graphs_dir)
    assert out1["summary_csv"].exists()
    assert out1["graph_png"].exists()

    # Experiment 2 fixture
    exp2_csv = raw_dir / "exp2.csv"
    pd.DataFrame(
        [
            {
                "experiment": "experiment2_task_completion",
                "parameter": "baseline",
                "run": 1,
                "timestamp": "2026-12-06T00:00:00Z",
                "latency_ms": 15.0,
                "success": True,
                "status_code": 200,
                "configuration": "baseline_no_saga",
                "llm_mode": "mock",
                "llm_ms": 12.0,
                "network_ms": 3.0,
                "saga_auth_ms": 0.0,
                "total_task_ms": 15.0,
            },
            {
                "experiment": "experiment2_task_completion",
                "parameter": "saga",
                "run": 1,
                "timestamp": "2026-12-06T00:00:01Z",
                "latency_ms": 215.0,
                "success": True,
                "status_code": 200,
                "configuration": "saga_enabled",
                "llm_mode": "mock",
                "llm_ms": 12.0,
                "network_ms": 5.0,
                "saga_auth_ms": 198.0,
                "total_task_ms": 215.0,
            },
        ]
    ).to_csv(exp2_csv, index=False)
    out2 = summarize_and_plot_experiment2(exp2_csv, proc_dir, graphs_dir)
    assert out2["summary_csv"].exists()
    assert out2["graph_png"].exists()

    # Experiment 3 fixture + capacity helper
    exp3_csv = raw_dir / "exp3.csv"
    pd.DataFrame(
        [
            {
                "experiment": "experiment3_provider_throughput",
                "parameter": "clients=1",
                "run": 1,
                "timestamp": "2026-12-06T00:00:00Z",
                "latency_ms": 20.0,
                "success": True,
                "status_code": 200,
                "concurrency": 1,
                "wall_duration_sec": 0.5,
                "rps": 20.0,
            },
            {
                "experiment": "experiment3_provider_throughput",
                "parameter": "clients=10",
                "run": 1,
                "timestamp": "2026-12-06T00:00:01Z",
                "latency_ms": 80.0,
                "success": True,
                "status_code": 200,
                "concurrency": 10,
                "wall_duration_sec": 0.25,
                "rps": 100.0,
            },
        ]
    ).to_csv(exp3_csv, index=False)
    out3 = summarize_and_plot_experiment3(exp3_csv, proc_dir, graphs_dir)
    assert out3["summary_csv"].exists()
    assert out3["graph_png"].exists()

    tput = _measure_throughput_from_exp3_csv(exp3_csv)
    assert tput["source_concurrency"] == 10
    assert tput["otk_throughput_rps"] == pytest.approx(4.0)

    # Experiment 4 fixture
    exp4_csv = raw_dir / "exp4.csv"
    pd.DataFrame(
        [
            {
                "experiment": "experiment4_agent_capacity",
                "parameter": "lifetime=1h",
                "run": 1,
                "timestamp": "2026-12-06T00:00:00Z",
                "latency_ms": 10.0,
                "success": True,
                "status_code": 200,
                "token_lifetime_hours": 1,
                "token_lifetime_seconds": 3600,
                "otk_throughput_rps": 100.0,
                "estimated_supported_agents": 360000.0,
            }
        ]
    ).to_csv(exp4_csv, index=False)
    out4 = summarize_and_plot_experiment4(exp4_csv, proc_dir, graphs_dir)
    assert out4["summary_csv"].exists()
    assert out4["graph_png"].exists()

