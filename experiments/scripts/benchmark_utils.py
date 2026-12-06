"""Reusable benchmarking, timing, resource monitoring, and CSV storage utilities.

All latency measurements use ``time.perf_counter_ns()`` for nanosecond precision.
Failed requests are always recorded with ``success=False`` and never silently dropped.
"""

from __future__ import annotations

import csv
import logging
import os
import re
import socket
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
import psutil
import requests
import yaml
from pymongo import MongoClient


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "experiments" / "config" / "benchmark_config.yaml"

_SECRET_PATTERNS = [
    re.compile(r"(AQ\.[A-Za-z0-9_\-]+)"),
    re.compile(r"(AIza[0-9A-Za-z\-_]{20,})"),
    re.compile(r"(sk-[A-Za-z0-9\-_]{16,})"),
    re.compile(r"(eyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+)"),
]


def resolve_path(path_like: str | Path) -> Path:
    """Resolve a path relative to the project root if it is not already absolute."""
    path = Path(path_like)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def load_benchmark_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load the YAML benchmark configuration."""
    path = resolve_path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def utc_timestamp_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def file_timestamp() -> str:
    """Return a filesystem-safe UTC timestamp string for unique result filenames."""
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")


def redact_secrets(text: str) -> str:
    """Redact potential API keys or JWTs from log or error strings."""
    if not text:
        return text
    sanitized = str(text)
    for pattern in _SECRET_PATTERNS:
        sanitized = pattern.sub("[REDACTED]", sanitized)
    return sanitized


def setup_experiment_logger(name: str, logs_dir: str | Path = "experiments/logs") -> logging.Logger:
    """Create a logger that writes to both console and a timestamped log file."""
    log_dir_path = resolve_path(logs_dir)
    log_dir_path.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(f"saga.experiments.{name}")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

        log_file = log_dir_path / f"{name}_{file_timestamp()}.log"
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def ns_to_ms(elapsed_ns: int | float) -> float:
    """Convert nanoseconds to milliseconds."""
    return float(elapsed_ns) / 1_000_000.0


@dataclass
class TimingResult:
    """Container for a single high-resolution timing measurement."""

    start_ns: int = 0
    end_ns: int = 0

    @property
    def elapsed_ns(self) -> int:
        return max(0, self.end_ns - self.start_ns)

    @property
    def elapsed_ms(self) -> float:
        return ns_to_ms(self.elapsed_ns)


@contextmanager
def measure_time_ns():
    """Context manager measuring wall-clock duration via ``time.perf_counter_ns()``."""
    result = TimingResult(start_ns=time.perf_counter_ns())
    try:
        yield result
    finally:
        result.end_ns = time.perf_counter_ns()


@dataclass
class ResourceSnapshot:
    """CPU and memory metrics captured during a benchmark step."""

    system_cpu_percent: float
    process_cpu_percent: float
    process_rss_mb: float
    provider_cpu_percent: Optional[float] = None
    provider_rss_mb: Optional[float] = None


class ResourceSampler:
    """Samples CPU and RSS memory for the current process and optional Provider process."""

    def __init__(self) -> None:
        self._self_proc = psutil.Process(os.getpid())
        self._self_proc.cpu_percent(interval=None)
        psutil.cpu_percent(interval=None)
        self._provider_proc = self._find_provider_process()
        if self._provider_proc is not None:
            try:
                self._provider_proc.cpu_percent(interval=None)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                self._provider_proc = None

    @staticmethod
    def _find_provider_process() -> Optional[psutil.Process]:
        for proc in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                cmdline = " ".join(proc.info.get("cmdline") or [])
                if "provider.py" in cmdline or "saga.provider" in cmdline:
                    return proc
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        return None

    def refresh_provider_process(self) -> None:
        """Re-discover the local Provider process if started after sampler initialization."""
        if self._provider_proc is None or not self._provider_proc.is_running():
            self._provider_proc = self._find_provider_process()
            if self._provider_proc is not None:
                try:
                    self._provider_proc.cpu_percent(interval=None)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    self._provider_proc = None

    def snapshot(self) -> ResourceSnapshot:
        """Capture current CPU (%) and RSS memory (MB) metrics."""
        self.refresh_provider_process()
        sys_cpu = psutil.cpu_percent(interval=None)
        proc_cpu = self._self_proc.cpu_percent(interval=None)
        proc_rss = self._self_proc.memory_info().rss / (1024.0 * 1024.0)

        prov_cpu: Optional[float] = None
        prov_rss: Optional[float] = None
        if self._provider_proc is not None:
            try:
                prov_cpu = self._provider_proc.cpu_percent(interval=None)
                prov_rss = self._provider_proc.memory_info().rss / (1024.0 * 1024.0)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                self._provider_proc = None

        return ResourceSnapshot(
            system_cpu_percent=round(sys_cpu, 3),
            process_cpu_percent=round(proc_cpu, 3),
            process_rss_mb=round(proc_rss, 3),
            provider_cpu_percent=round(prov_cpu, 3) if prov_cpu is not None else None,
            provider_rss_mb=round(prov_rss, 3) if prov_rss is not None else None,
        )


def compute_latency_stats(values: Sequence[float]) -> Dict[str, float]:
    """Compute mean, median, std, min, max, p95, and p99 for numeric values."""
    arr = np.asarray(list(values), dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return {
            "count": 0,
            "mean": float("nan"),
            "median": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "p95": float("nan"),
            "p99": float("nan"),
        }
    std_val = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": std_val,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
    }


def summarize_records(records: Sequence[Dict[str, Any]], value_col: str = "latency_ms") -> Dict[str, Any]:
    """Summarize a collection of benchmark measurement dictionaries."""
    total = len(records)
    success_records = [r for r in records if bool(r.get("success"))]
    failed_records = [r for r in records if not bool(r.get("success"))]
    latencies = [float(r[value_col]) for r in success_records if r.get(value_col) is not None]
    stats = compute_latency_stats(latencies)
    stats["total_requests"] = total
    stats["success_count"] = len(success_records)
    stats["failure_count"] = len(failed_records)
    return stats


class BenchmarkCSVWriter:
    """Thread-safe writer for timestamped raw benchmark CSV files."""

    REQUIRED_BASE_COLUMNS = [
        "experiment",
        "parameter",
        "run",
        "timestamp",
        "latency_ms",
        "success",
        "status_code",
    ]

    def __init__(
        self,
        experiment_name: str,
        raw_dir: str | Path = "experiments/results/raw",
        extra_columns: Optional[Iterable[str]] = None,
    ) -> None:
        self.experiment_name = experiment_name
        self.raw_dir = resolve_path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.output_path = self.raw_dir / f"{experiment_name}_{file_timestamp()}.csv"

        self.columns: List[str] = list(self.REQUIRED_BASE_COLUMNS)
        if extra_columns:
            for col in extra_columns:
                if col not in self.columns:
                    self.columns.append(col)

        self._lock = threading.Lock()
        self._rows: List[Dict[str, Any]] = []
        self._initialized = False

    def _ensure_header(self) -> None:
        if not self._initialized:
            with open(self.output_path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=self.columns, extrasaction="ignore")
                writer.writeheader()
            self._initialized = True

    def record(self, row: Dict[str, Any]) -> Dict[str, Any]:
        """Append a single measurement record to memory and flush it to disk."""
        clean_row = dict(row)
        clean_row.setdefault("experiment", self.experiment_name)
        clean_row.setdefault("timestamp", utc_timestamp_iso())
        if "error_message" in clean_row and clean_row["error_message"]:
            clean_row["error_message"] = redact_secrets(str(clean_row["error_message"]))

        with self._lock:
            self._ensure_header()
            with open(self.output_path, "a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=self.columns, extrasaction="ignore")
                writer.writerow(clean_row)
            self._rows.append(clean_row)
        return clean_row

    def to_dataframe(self) -> pd.DataFrame:
        """Return all recorded rows as a pandas DataFrame."""
        with self._lock:
            if not self._rows:
                return pd.DataFrame(columns=self.columns)
            return pd.DataFrame(self._rows)


def check_tcp_port(host: str, port: int, timeout: float = 1.5) -> bool:
    """Return True if a TCP port is accepting connections."""
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def find_free_port(host: str = "127.0.0.1") -> int:
    """Bind an ephemeral socket to find an unused TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def ensure_local_no_proxy() -> None:
    """Ensure 127.0.0.1 and localhost bypass any HTTP/HTTPS proxy env vars."""
    for key in ("NO_PROXY", "no_proxy"):
        existing = os.environ.get(key, "")
        parts = [p.strip() for p in existing.split(",") if p.strip()]
        for host in ("127.0.0.1", "localhost"):
            if host not in parts:
                parts.append(host)
        os.environ[key] = ",".join(parts)


def preflight_check(
    config: Dict[str, Any],
    require_mongo: bool = True,
    require_ca: bool = True,
    require_provider: bool = True,
    client_cert: Optional[tuple[str, str]] = None,
) -> Dict[str, Any]:
    """Verify MongoDB, CA HTTP endpoint, and Provider mTLS endpoint before running benchmarks."""
    ensure_local_no_proxy()
    saga_cfg = config.get("saga", {})
    status: Dict[str, Any] = {
        "mongodb_ok": False,
        "ca_ok": False,
        "provider_ok": False,
        "errors": [],
    }

    if require_mongo:
        mongo_uri = saga_cfg.get("mongo_uri", "mongodb://localhost:27017/saga")
        try:
            client = MongoClient(mongo_uri, serverSelectionTimeoutMS=3000)
            client.admin.command("ping")
            client.close()
            status["mongodb_ok"] = True
        except Exception as exc:
            status["errors"].append(f"MongoDB connection failed ({mongo_uri}): {exc}")

    if require_ca:
        ca_endpoint = saga_cfg.get("ca_endpoint", "http://127.0.0.1:8000").rstrip("/")
        try:
            resp = requests.get(f"{ca_endpoint}/ca.crt", timeout=3.0)
            if resp.status_code == 200 and b"BEGIN CERTIFICATE" in resp.content:
                status["ca_ok"] = True
            else:
                status["errors"].append(
                    f"CA endpoint returned unexpected status {resp.status_code} at {ca_endpoint}/ca.crt"
                )
        except Exception as exc:
            status["errors"].append(f"CA HTTP server unreachable ({ca_endpoint}): {exc}")

    if require_provider:
        provider_endpoint = saga_cfg.get("provider_endpoint", "https://127.0.0.1:5000").rstrip("/")
        ca_cert = str(resolve_path(saga_cfg.get("ca_cert_path", "saga/ca/ca.crt")))
        if client_cert is not None:
            try:
                resp = requests.get(
                    f"{provider_endpoint}/certificate",
                    verify=ca_cert,
                    cert=client_cert,
                    timeout=5.0,
                )
                if resp.status_code == 200 and "certificate" in resp.json():
                    status["provider_ok"] = True
                else:
                    status["errors"].append(
                        f"Provider /certificate returned status {resp.status_code}"
                    )
            except Exception as exc:
                status["errors"].append(f"Provider mTLS endpoint failed ({provider_endpoint}): {exc}")
        else:
            # Provider enforces ssl.CERT_REQUIRED at TLS handshake; verify TCP socket reachability
            # when no client cert has been provisioned yet.
            parsed_host_port = provider_endpoint.split("://", 1)[-1].split("/", 1)[0]
            host, port_str = parsed_host_port.split(":", 1)
            if check_tcp_port(host, int(port_str), timeout=3.0):
                status["provider_ok"] = True
            else:
                status["errors"].append(f"Provider TCP endpoint unreachable ({provider_endpoint})")

    return status

