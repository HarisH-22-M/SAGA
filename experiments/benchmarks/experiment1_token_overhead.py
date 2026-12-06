"""Experiment 1: Token Quota (Qmax) vs. SAGA Protocol Overhead.

Evaluates how varying the SAGA token communication quota ``Qmax`` affects:
- Token generation time (AES-GCM token encryption on the receiver)
- Authorization & handshake time (TLS 1.3 + cert/sig verification + DH/HKDF + token check)
- Provider communication time (mTLS HTTPS ``POST /access`` requests)
- Total protocol overhead across a controlled multi-message workload
- Number of Provider ``/access`` requests

Uses the real CA, real SAGA Provider, real MongoDB backend, and real ``saga.agent.Agent``
implementation with isolated ``bench_*`` test identities.
"""

from __future__ import annotations

import argparse
import math
import socket
import ssl
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

import requests

import saga.config
from saga.agent import Agent

from experiments.scripts.benchmark_utils import (
    BenchmarkCSVWriter,
    ResourceSampler,
    compute_latency_stats,
    file_timestamp,
    load_benchmark_config,
    measure_time_ns,
    ns_to_ms,
    preflight_check,
    resolve_path,
    setup_experiment_logger,
    utc_timestamp_iso,
)
from experiments.scripts.plot_results import summarize_and_plot_experiment1
from experiments.scripts.saga_client import (
    DeterministicLocalAgent,
    LocalSAGAServices,
    cleanup_benchmark_records,
    provision_benchmark_agent,
)


class InstrumentedReceivingAgent(Agent):
    """Subclass of SAGA Agent that records token generation timing and supports clean shutdown."""

    def __init__(self, workdir: str, material: dict, local_agent=None) -> None:
        super().__init__(workdir=workdir, material=material, local_agent=local_agent)
        self._metrics_lock = threading.Lock()
        self.token_gen_ns_history: List[int] = []

    def generate_token(self, recipient_pac, sdhk) -> bytes:
        with measure_time_ns() as t:
            token_bytes = super().generate_token(recipient_pac, sdhk)
        with self._metrics_lock:
            self.token_gen_ns_history.append(t.elapsed_ns)
        return token_bytes

    def pop_token_gen_ns(self) -> List[int]:
        with self._metrics_lock:
            items = list(self.token_gen_ns_history)
            self.token_gen_ns_history.clear()
            return items

    def listen_until(self, stop_event: threading.Event, ready_event: threading.Event) -> None:
        """Accept incoming mTLS agent connections until ``stop_event`` is set."""
        context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        context.options |= ssl.OP_NO_TLSv1 | ssl.OP_NO_TLSv1_1 | ssl.OP_NO_TLSv1_2
        context.verify_mode = ssl.CERT_REQUIRED
        context.load_verify_locations(saga.config.CA_CERT_PATH)
        context.load_cert_chain(
            certfile=self.workdir + "agent.crt",
            keyfile=self.workdir + "agent.key",
        )

        bindsocket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        bindsocket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        bindsocket.bind((self.IP, int(self.port)))
        bindsocket.listen(16)
        bindsocket.settimeout(0.25)
        ready_event.set()

        try:
            while not stop_event.is_set():
                try:
                    newsocket, fromaddr = bindsocket.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break

                try:
                    conn = context.wrap_socket(newsocket, server_side=True)
                except ssl.SSLError:
                    try:
                        newsocket.close()
                    except OSError:
                        pass
                    continue

                worker = threading.Thread(
                    target=self.handle_i_agent_connection,
                    args=(conn, fromaddr),
                    daemon=True,
                )
                worker.start()
        finally:
            bindsocket.close()


class CountingLocalAgent(DeterministicLocalAgent):
    """Counts local agent invocations and tracks time spent inside local_agent.run()."""

    def __init__(self, target_messages: Optional[int] = None) -> None:
        super().__init__(max_turns=None, delay_sec=0.0, response_prefix="MSG")
        self.target_messages = target_messages
        self.local_run_ns = 0
        self.calls = 0

    def reset_counters(self, target_messages: Optional[int] = None) -> None:
        self.turn_counter = 0
        self.local_run_ns = 0
        self.calls = 0
        self.target_messages = target_messages

    def run(self, query: str, initiating_agent: bool, agent_instance=None, **kwargs):
        with measure_time_ns() as t:
            self.calls += 1
            if self.target_messages is not None and initiating_agent and self.calls >= self.target_messages:
                # Signal completion once the target message count for this run is reached
                res = (self, self.task_finished_token)
            else:
                res = super().run(query, initiating_agent, agent_instance=agent_instance, **kwargs)
        self.local_run_ns += t.elapsed_ns
        return res


class InstrumentedInitiatingAgent(Agent):
    """Subclass of SAGA Agent that measures Provider /access, auth, and token check timings."""

    def __init__(self, workdir: str, material: dict, local_agent=None) -> None:
        super().__init__(workdir=workdir, material=material, local_agent=local_agent)
        self.provider_comm_ns = 0
        self.provider_requests = 0
        self.last_status_code = 0
        self.last_error: Optional[str] = None
        self.token_check_ns = 0

    def reset_run_metrics(self) -> None:
        self.provider_comm_ns = 0
        self.provider_requests = 0
        self.last_status_code = 0
        self.last_error = None
        self.token_check_ns = 0

    def access(self, t_aid: str):
        self.provider_requests += 1
        url = f"{saga.config.PROVIDER_CONFIG['endpoint']}/access"
        with measure_time_ns() as t:
            try:
                response = requests.post(
                    url,
                    json={"i_aid": self.aid, "t_aid": t_aid},
                    verify=saga.config.CA_CERT_PATH,
                    cert=(self.workdir + "agent.crt", self.workdir + "agent.key"),
                    timeout=15.0,
                )
                self.last_status_code = response.status_code
            except Exception as exc:
                self.last_status_code = 0
                self.last_error = str(exc)
                self.provider_comm_ns += t.elapsed_ns
                return None

        self.provider_comm_ns += t.elapsed_ns
        if response.status_code == 200:
            import bson.json_util
            import json

            return bson.json_util.loads(json.dumps(response.json()))
        self.last_error = f"HTTP {response.status_code}: {response.text}"
        return None

    def received_token_is_valid(self, token: str) -> bool:
        with measure_time_ns() as t:
            valid = super().received_token_is_valid(token)
        self.token_check_ns += t.elapsed_ns
        return valid


def execute_qmax_workload(
    initiator: InstrumentedInitiatingAgent,
    receiver: InstrumentedReceivingAgent,
    initiator_local: CountingLocalAgent,
    receiver_local: CountingLocalAgent,
    receiver_aid: str,
    qmax: int,
    messages_per_run: int,
) -> Dict[str, Any]:
    """Run ``messages_per_run`` controlled exchanges under the given ``qmax``."""
    # Clear any stale cached tokens so each run starts fresh at the tested Qmax
    with initiator.received_tokens_lock:
        initiator.received_tokens.clear()
        initiator.aid_to_token.clear()
    with receiver.active_tokens_lock:
        receiver.active_tokens.clear()

    initiator.reset_run_metrics()
    receiver.pop_token_gen_ns()
    initiator_local.reset_counters(target_messages=messages_per_run)
    receiver_local.reset_counters(target_messages=None)

    previous_qmax = saga.config.Q_MAX
    saga.config.Q_MAX = int(qmax)

    messages_completed = 0
    connect_calls = 0
    error_message = ""
    success = True

    try:
        with measure_time_ns() as total_t:
            while messages_completed < messages_per_run:
                remaining = messages_per_run - messages_completed
                # Configure initiator local agent so it emits <TASK_FINISHED> only on the final target message
                initiator_local.target_messages = messages_per_run
                before_calls = initiator_local.calls

                connect_calls += 1
                initiator.connect(receiver_aid, f"BENCH_QUERY_{messages_completed + 1}")

                if initiator.last_error:
                    success = False
                    error_message = initiator.last_error
                    break

                # Each connect() delivers at most `qmax` messages before quota hits 0
                # (or completes at `messages_per_run` via <TASK_FINISHED>).
                sent_this_session = initiator_local.calls - before_calls
                # On a quota-exhausted loop, initiator_local.run runs once per reply received
                # (i.e., `qmax` replies = `qmax` messages). If target reached via TASK_FINISHED,
                # initiator_local.calls reached `messages_per_run`.
                if sent_this_session <= 0:
                    success = False
                    error_message = error_message or "Zero messages completed in connect() session"
                    break

                messages_completed += min(remaining, sent_this_session)
    except Exception as exc:
        success = False
        error_message = str(exc)
    finally:
        saga.config.Q_MAX = previous_qmax

    token_gen_ns_list = receiver.pop_token_gen_ns()
    token_gen_ms = ns_to_ms(sum(token_gen_ns_list))
    provider_comm_ms = ns_to_ms(initiator.provider_comm_ns)
    local_agent_ms = ns_to_ms(initiator_local.local_run_ns + receiver_local.local_run_ns)
    total_wall_ms = total_t.elapsed_ms

    # Protocol overhead excludes local agent processing time
    protocol_overhead_ms = max(0.0, total_wall_ms - local_agent_ms)
    # Authorization & handshake time is the non-Provider SAGA overhead
    auth_ms = max(0.0, protocol_overhead_ms - provider_comm_ms)

    status_code = initiator.last_status_code if initiator.last_status_code else (200 if success else 0)
    if success and messages_completed < messages_per_run:
        success = False
        error_message = error_message or f"Completed {messages_completed}/{messages_per_run} messages"

    return {
        "latency_ms": protocol_overhead_ms,
        "success": success,
        "status_code": status_code,
        "messages_requested": messages_per_run,
        "messages_completed": messages_completed,
        "connect_calls": connect_calls,
        "provider_requests": initiator.provider_requests,
        "token_gen_ms": round(token_gen_ms, 4),
        "auth_ms": round(auth_ms, 4),
        "provider_comm_ms": round(provider_comm_ms, 4),
        "protocol_overhead_ms": round(protocol_overhead_ms, 4),
        "error_message": error_message,
    }


def run_experiment1(
    config_path: Optional[str] = None,
    qmax_values: Optional[List[int]] = None,
    messages_per_run: Optional[int] = None,
    measured_runs: Optional[int] = None,
    warmup_runs: Optional[int] = None,
    auto_start_services: bool = False,
    keep_test_data: bool = False,
    generate_plot: bool = True,
) -> Dict[str, Any]:
    """Execute Experiment 1 end-to-end and return paths and summary statistics."""
    cfg = load_benchmark_config(config_path)
    exp_cfg = cfg["experiment1"]
    saga_cfg = cfg["saga"]
    paths_cfg = cfg["paths"]

    qmax_list = qmax_values or [int(q) for q in exp_cfg["qmax_values"]]
    msgs_per_run = int(messages_per_run or exp_cfg["messages_per_run"])
    n_runs = int(measured_runs if measured_runs is not None else exp_cfg["measured_runs"])
    n_warmup = int(warmup_runs if warmup_runs is not None else exp_cfg["warmup_runs"])

    logger = setup_experiment_logger("experiment1", paths_cfg["logs_dir"])
    sampler = ResourceSampler()

    run_tag = file_timestamp()
    short_id = uuid.uuid4().hex[:8]
    uid_prefix = f"b1_{short_id}"
    cred_dir = resolve_path(paths_cfg["bench_credentials_dir"]) / run_tag
    ca_cert_path = str(resolve_path(saga_cfg["ca_cert_path"]))
    provider_endpoint = saga_cfg["provider_endpoint"].rstrip("/")

    # Calculate exact OTK pool needed across warmup + all measured runs
    otks_needed = sum(n_runs * math.ceil(msgs_per_run / q) for q in qmax_list)
    otks_needed += n_warmup * math.ceil(msgs_per_run / max(1, min(qmax_list)))
    otk_pool = max(int(exp_cfg.get("receiver_otk_pool", 1000)), otks_needed + 50)

    csv_writer = BenchmarkCSVWriter(
        experiment_name=exp_cfg["name"],
        raw_dir=paths_cfg["raw_results_dir"],
        extra_columns=[
            "qmax",
            "messages_requested",
            "messages_completed",
            "connect_calls",
            "provider_requests",
            "token_gen_ms",
            "auth_ms",
            "provider_comm_ms",
            "protocol_overhead_ms",
            "system_cpu_percent",
            "process_cpu_percent",
            "process_rss_mb",
            "provider_cpu_percent",
            "provider_rss_mb",
            "error_message",
        ],
    )

    logger.info(
        "Starting Experiment 1: Qmax=%s, messages/run=%d, warmup=%d, runs=%d, OTK pool=%d",
        qmax_list,
        msgs_per_run,
        n_warmup,
        n_runs,
        otk_pool,
    )

    with LocalSAGAServices(cfg, auto_start=auto_start_services, logger=logger):
        pre = preflight_check(cfg, require_mongo=True, require_ca=True, require_provider=True)
        if pre["errors"]:
            raise RuntimeError("Preflight check failed: " + "; ".join(pre["errors"]))

        try:
            recv_info = provision_benchmark_agent(
                uid=f"{uid_prefix}_r@b.test",
                password="bench-password",
                agent_name="rx",
                base_dir=cred_dir / "recv",
                provider_endpoint=provider_endpoint,
                ca_cert_path=ca_cert_path,
                num_one_time_keys=otk_pool,
                budget=otk_pool + 1000,
                timeout=float(saga_cfg.get("request_timeout_sec", 15.0)),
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
                timeout=float(saga_cfg.get("request_timeout_sec", 15.0)),
            )

            # Verify mTLS /certificate explicitly with provisioned client cert
            pre_cert = preflight_check(
                cfg,
                require_mongo=False,
                require_ca=False,
                require_provider=True,
                client_cert=init_info["user_cert_tuple"],
            )
            if pre_cert["errors"]:
                raise RuntimeError("Provider mTLS check failed: " + "; ".join(pre_cert["errors"]))

            recv_local = CountingLocalAgent()
            init_local = CountingLocalAgent(target_messages=msgs_per_run)

            receiver_agent = InstrumentedReceivingAgent(
                workdir=str(recv_info["workdir"]),
                material=recv_info["material"],
                local_agent=recv_local,
            )
            initiator_agent = InstrumentedInitiatingAgent(
                workdir=str(init_info["workdir"]),
                material=init_info["material"],
                local_agent=init_local,
            )

            stop_event = threading.Event()
            ready_event = threading.Event()
            listener_thread = threading.Thread(
                target=receiver_agent.listen_until,
                args=(stop_event, ready_event),
                daemon=True,
            )
            listener_thread.start()
            if not ready_event.wait(timeout=5.0):
                raise RuntimeError("Receiving agent failed to start TLS listener.")

            try:
                # Warm-up runs (not written to raw CSV)
                for w in range(1, n_warmup + 1):
                    warm_q = qmax_list[min(len(qmax_list) - 1, 1)]
                    logger.info("Warmup run %d/%d (Qmax=%d)...", w, n_warmup, warm_q)
                    execute_qmax_workload(
                        initiator=initiator_agent,
                        receiver=receiver_agent,
                        initiator_local=init_local,
                        receiver_local=recv_local,
                        receiver_aid=recv_info["aid"],
                        qmax=warm_q,
                        messages_per_run=min(msgs_per_run, 10),
                    )

                # Measured runs
                for qmax in qmax_list:
                    run_overheads: List[float] = []
                    for run_idx in range(1, n_runs + 1):
                        res = execute_qmax_workload(
                            initiator=initiator_agent,
                            receiver=receiver_agent,
                            initiator_local=init_local,
                            receiver_local=recv_local,
                            receiver_aid=recv_info["aid"],
                            qmax=qmax,
                            messages_per_run=msgs_per_run,
                        )
                        snap = sampler.snapshot()
                        row = {
                            "experiment": exp_cfg["name"],
                            "parameter": f"Qmax={qmax}",
                            "qmax": qmax,
                            "run": run_idx,
                            "timestamp": utc_timestamp_iso(),
                            **res,
                            "system_cpu_percent": snap.system_cpu_percent,
                            "process_cpu_percent": snap.process_cpu_percent,
                            "process_rss_mb": snap.process_rss_mb,
                            "provider_cpu_percent": snap.provider_cpu_percent,
                            "provider_rss_mb": snap.provider_rss_mb,
                        }
                        csv_writer.record(row)
                        if res["success"]:
                            run_overheads.append(res["protocol_overhead_ms"])
                        logger.info(
                            "Qmax=%d run=%d/%d success=%s overhead=%.2f ms (provider=%.2f ms, auth=%.2f ms, token_gen=%.2f ms, prov_reqs=%d)",
                            qmax,
                            run_idx,
                            n_runs,
                            res["success"],
                            res["protocol_overhead_ms"],
                            res["provider_comm_ms"],
                            res["auth_ms"],
                            res["token_gen_ms"],
                            res["provider_requests"],
                        )

                    stats = compute_latency_stats(run_overheads)
                    logger.info(
                        "Qmax=%d summary: mean=%.2f ms, median=%.2f ms, std=%.2f ms, p95=%.2f ms, p99=%.2f ms",
                        qmax,
                        stats["mean"],
                        stats["median"],
                        stats["std"],
                        stats["p95"],
                        stats["p99"],
                    )
            finally:
                stop_event.set()
                listener_thread.join(timeout=5.0)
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
        outputs = summarize_and_plot_experiment1(
            csv_path=csv_writer.output_path,
            processed_dir=resolve_path(paths_cfg["processed_results_dir"]),
            graphs_dir=resolve_path(paths_cfg["graphs_dir"]),
        )
        result.update(outputs)
        logger.info("Generated summary=%s and graph=%s", outputs["summary_csv"], outputs["graph_png"])

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run SAGA Experiment 1: Token quota (Qmax) vs protocol overhead."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to benchmark_config.yaml")
    parser.add_argument(
        "--qmax",
        type=str,
        default=None,
        help="Comma-separated Qmax values (e.g. 1,5,10,20,50,100)",
    )
    parser.add_argument("--messages", type=int, default=None, help="Controlled messages per run")
    parser.add_argument("--runs", type=int, default=None, help="Measured runs per Qmax")
    parser.add_argument("--warmup", type=int, default=None, help="Warm-up runs before measurement")
    parser.add_argument(
        "--auto-start-services",
        action="store_true",
        help="Automatically start local CA and Provider if they are not already running.",
    )
    parser.add_argument(
        "--keep-test-data",
        action="store_true",
        help="Keep bench_* test users/agents in MongoDB after completion.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip generating processed CSV and PNG graph after benchmarking.",
    )
    args = parser.parse_args()

    qmax_list = (
        [int(item.strip()) for item in args.qmax.split(",") if item.strip()]
        if args.qmax
        else None
    )

    outputs = run_experiment1(
        config_path=args.config,
        qmax_values=qmax_list,
        messages_per_run=args.messages,
        measured_runs=args.runs,
        warmup_runs=args.warmup,
        auto_start_services=args.auto_start_services,
        keep_test_data=args.keep_test_data,
        generate_plot=not args.no_plot,
    )
    print("Experiment 1 completed:", outputs)


if __name__ == "__main__":
    main()

