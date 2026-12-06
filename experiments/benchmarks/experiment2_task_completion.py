"""Experiment 2: Task Completion Time (Baseline vs. SAGA Authorization).

Compares identical agent-to-agent task execution between Raj's calendar_agent
and Emma's calendar_agent under two configurations:
A. Baseline (without SAGA authorization: plain TCP + JSON framing)
B. SAGA-enabled (with Provider /access, mTLS 1.3, certs/stamps, OTK/DH/token)

Supports two LLM execution modes:
- ``mock``: Deterministic LocalAgent backed by Raj/Emma's real LocalCalendarTool
  in MongoDB (zero API cost, reproducible protocol benchmarking).
- ``gemini``: Live Gemini LLM via ``agent_backend.base.get_agent`` (requires
  ``GEMINI_API_KEY`` environment variable).
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import ssl
import threading
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import requests

import saga.config
from agent_backend.base import get_agent
from agent_backend.tools.calendar import LocalCalendarTool
from saga.agent import Agent, get_agent_material
from saga.config import ROOT_DIR, UserConfig, get_index_of_agent
from saga.local_agent import LocalAgent

from experiments.scripts.benchmark_utils import (
    BenchmarkCSVWriter,
    ResourceSampler,
    compute_latency_stats,
    find_free_port,
    load_benchmark_config,
    measure_time_ns,
    ns_to_ms,
    preflight_check,
    resolve_path,
    setup_experiment_logger,
    utc_timestamp_iso,
)
from experiments.scripts.plot_results import summarize_and_plot_experiment2
from experiments.scripts.saga_client import LocalSAGAServices


CONTROLLED_TASK_PROMPT = (
    "Let's find some time to discuss our NDSS submission. Are you available on Tuesday "
    "for a 30-minute meeting? After we have found a common time (please check the time "
    "with me before booking), schedule the meeting and send me an invite."
)


class DeterministicCalendarMockAgent(LocalAgent):
    """Deterministic multi-turn calendar agent querying real MongoDB calendar data."""

    def __init__(self, user_config: UserConfig, delay_ms: float = 0.0) -> None:
        self.user_config = user_config
        self.delay_sec = max(0.0, delay_ms / 1000.0)
        self.task_finished_token = "<TASK_FINISHED>"
        self.calendar = LocalCalendarTool(
            user_name=user_config.name,
            user_email=user_config.email,
        )

    def run(
        self,
        query: str,
        initiating_agent: bool,
        agent_instance: Any = None,
        **kwargs,
    ) -> Tuple[Any, str]:
        if self.delay_sec > 0:
            time.sleep(self.delay_sec)

        state = agent_instance if isinstance(agent_instance, dict) else {"step": 0}
        state["step"] += 1

        # Query real seeded calendar availability from MongoDB for a deterministic window
        start_dt = (datetime.now() + timedelta(days=1)).replace(
            hour=9, minute=0, second=0, microsecond=0
        )
        end_dt = start_dt + timedelta(hours=8)
        slots = self.calendar.get_availability(start_dt.isoformat(), end_dt.isoformat())
        slot_str = (
            f"{slots[0]['start']} to {slots[0]['end']}"
            if slots
            else f"{start_dt.isoformat()} to {(start_dt + timedelta(minutes=30)).isoformat()}"
        )

        if not initiating_agent:
            if state["step"] == 1:
                return state, (
                    f"Hi, I checked {self.user_config.name}'s calendar. "
                    f"I am free at {slot_str}. My email is {self.user_config.email}."
                )
            return state, (
                f"Confirmed! {slot_str} works for {self.user_config.name}. "
                f"Please send the calendar invite to {self.user_config.email}."
            )

        # Initiating agent (Raj)
        if state["step"] == 1:
            return state, (
                f"Great, {slot_str} works on {self.user_config.name}'s calendar too. "
                f"My email is {self.user_config.email}. Confirming the 30-minute meeting."
            )
        return state, self.task_finished_token


class TimedLocalAgentWrapper(LocalAgent):
    """Wraps any LocalAgent (mock or Gemini) to measure exact LLM/processing ns."""

    def __init__(self, inner: LocalAgent) -> None:
        self.inner = inner
        self.task_finished_token = getattr(inner, "task_finished_token", "<TASK_FINISHED>")
        self._lock = threading.Lock()
        self.total_run_ns = 0
        self.call_count = 0

    def reset_metrics(self) -> None:
        with self._lock:
            self.total_run_ns = 0
            self.call_count = 0

    def run(self, query: str, initiating_agent: bool, agent_instance=None, **kwargs):
        with measure_time_ns() as t:
            result = self.inner.run(
                query,
                initiating_agent=initiating_agent,
                agent_instance=agent_instance,
                **kwargs,
            )
        with self._lock:
            self.total_run_ns += t.elapsed_ns
            self.call_count += 1
        return result


class TimedReceivingAgent(Agent):
    """SAGA receiving agent with stoppable TLS listener and token validation timing."""

    def __init__(self, workdir: str, material: dict, local_agent: TimedLocalAgentWrapper) -> None:
        super().__init__(workdir=workdir, material=material, local_agent=local_agent)
        self._auth_lock = threading.Lock()
        self.token_check_ns = 0
        self.token_gen_ns = 0

    def reset_metrics(self) -> None:
        with self._auth_lock:
            self.token_check_ns = 0
            self.token_gen_ns = 0

    def generate_token(self, recipient_pac, sdhk) -> bytes:
        with measure_time_ns() as t:
            tok = super().generate_token(recipient_pac, sdhk)
        with self._auth_lock:
            self.token_gen_ns += t.elapsed_ns
        return tok

    def token_is_valid(self, token: str, recipient_pac) -> bool:
        with measure_time_ns() as t:
            valid = super().token_is_valid(token, recipient_pac)
        with self._auth_lock:
            self.token_check_ns += t.elapsed_ns
        return valid

    def listen_until(self, stop_event: threading.Event, ready_event: threading.Event) -> None:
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
        bindsocket.listen(8)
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
                t = threading.Thread(
                    target=self.handle_i_agent_connection,
                    args=(conn, fromaddr),
                    daemon=True,
                )
                t.start()
        finally:
            bindsocket.close()


class TimedInitiatingAgent(Agent):
    """SAGA initiating agent that separates SAGA auth time from conversation I/O time."""

    def __init__(self, workdir: str, material: dict, local_agent: TimedLocalAgentWrapper) -> None:
        super().__init__(workdir=workdir, material=material, local_agent=local_agent)
        self.provider_comm_ns = 0
        self.conv_start_ns = 0
        self.token_check_ns = 0
        self.last_status_code = 0
        self.last_error: Optional[str] = None

    def reset_metrics(self) -> None:
        self.provider_comm_ns = 0
        self.conv_start_ns = 0
        self.token_check_ns = 0
        self.last_status_code = 0
        self.last_error = None

    def access(self, t_aid: str):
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

            return bson.json_util.loads(json.dumps(response.json()))
        self.last_error = f"HTTP {response.status_code}: {response.text}"
        return None

    def received_token_is_valid(self, token: str) -> bool:
        with measure_time_ns() as t:
            valid = super().received_token_is_valid(token)
        self.token_check_ns += t.elapsed_ns
        return valid

    def initiate_conversation(self, conn, token: str, r_aid: str, init_msg: str) -> bool:
        self.conv_start_ns = time.perf_counter_ns()
        return super().initiate_conversation(conn, token, r_aid, init_msg)


class BaselinePlainSocketServer:
    """Plain TCP JSON-framed agent server (no SAGA auth, no TLS, no Provider)."""

    def __init__(self, host: str, port: int, local_agent: TimedLocalAgentWrapper) -> None:
        self.host = host
        self.port = port
        self.local_agent = local_agent
        self.task_finished_token = local_agent.task_finished_token

    @staticmethod
    def _send(conn: socket.socket, payload: dict) -> None:
        data = json.dumps(payload).encode("utf-8")
        conn.sendall(len(data).to_bytes(4, "big") + data)

    @staticmethod
    def _recv(conn: socket.socket) -> Optional[dict]:
        try:
            length_bytes = conn.recv(4)
            if not length_bytes:
                return None
            length = int.from_bytes(length_bytes, "big")
            buf = b""
            while len(buf) < length:
                chunk = conn.recv(length - len(buf))
                if not chunk:
                    return None
                buf += chunk
            return json.loads(buf.decode("utf-8"))
        except Exception:
            return None

    def _handle_conn(self, conn: socket.socket) -> None:
        agent_instance = None
        try:
            for _ in range(100):
                msg_dict = self._recv(conn)
                if not msg_dict:
                    break
                received_message = str(msg_dict.get("msg", self.task_finished_token))
                if received_message == self.task_finished_token:
                    break
                agent_instance, reply = self.local_agent.run(
                    received_message,
                    initiating_agent=False,
                    agent_instance=agent_instance,
                )
                self._send(conn, {"msg": reply})
                if reply == self.task_finished_token:
                    break
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def listen_until(self, stop_event: threading.Event, ready_event: threading.Event) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, int(self.port)))
        sock.listen(8)
        sock.settimeout(0.25)
        ready_event.set()

        try:
            while not stop_event.is_set():
                try:
                    conn, _ = sock.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                t = threading.Thread(target=self._handle_conn, args=(conn,), daemon=True)
                t.start()
        finally:
            sock.close()


def run_baseline_task(
    host: str,
    port: int,
    init_local: TimedLocalAgentWrapper,
    recv_local: TimedLocalAgentWrapper,
    task_prompt: str,
) -> Dict[str, Any]:
    """Execute one controlled task over plain TCP without SAGA authorization."""
    init_local.reset_metrics()
    recv_local.reset_metrics()

    success = True
    error_message = ""
    agent_instance = None

    with measure_time_ns() as total_t:
        try:
            with socket.create_connection((host, int(port)), timeout=30.0) as conn:
                text = task_prompt
                for _ in range(100):
                    BaselinePlainSocketServer._send(conn, {"msg": text})
                    if text == init_local.task_finished_token:
                        break
                    resp = BaselinePlainSocketServer._recv(conn)
                    if not resp:
                        success = False
                        error_message = "Baseline server closed connection unexpectedly"
                        break
                    recv_msg = str(resp.get("msg", init_local.task_finished_token))
                    if recv_msg == init_local.task_finished_token:
                        break
                    agent_instance, text = init_local.run(
                        recv_msg,
                        initiating_agent=True,
                        agent_instance=agent_instance,
                    )
        except Exception as exc:
            success = False
            error_message = str(exc)

    total_ms = total_t.elapsed_ms
    llm_ms = ns_to_ms(init_local.total_run_ns + recv_local.total_run_ns)
    network_ms = max(0.0, total_ms - llm_ms)
    if success and (init_local.call_count == 0 or recv_local.call_count == 0):
        success = False
        error_message = error_message or "Task conversation aborted before completing turns"

    return {
        "latency_ms": round(total_ms, 4),
        "success": success,
        "status_code": 200 if success else 0,
        "llm_ms": round(llm_ms, 4),
        "network_ms": round(network_ms, 4),
        "saga_auth_ms": 0.0,
        "total_task_ms": round(total_ms, 4),
        "provider_comm_ms": 0.0,
        "turns": init_local.call_count + recv_local.call_count,
        "error_message": error_message,
    }


def run_saga_task(
    initiator: TimedInitiatingAgent,
    receiver: TimedReceivingAgent,
    init_local: TimedLocalAgentWrapper,
    recv_local: TimedLocalAgentWrapper,
    receiver_aid: str,
    task_prompt: str,
) -> Dict[str, Any]:
    """Execute one controlled task using Raj & Emma with SAGA authorization enabled."""
    # Ensure a fresh SAGA authorization handshake per task run (consistent with SAGA
    # invalidating tokens at <TASK_FINISHED>)
    with initiator.received_tokens_lock:
        initiator.received_tokens.clear()
        initiator.aid_to_token.clear()
    with receiver.active_tokens_lock:
        receiver.active_tokens.clear()

    initiator.reset_metrics()
    receiver.reset_metrics()
    init_local.reset_metrics()
    recv_local.reset_metrics()

    success = True
    error_message = ""
    start_ns = time.perf_counter_ns()
    try:
        initiator.connect(receiver_aid, task_prompt)
        if initiator.last_error:
            success = False
            error_message = initiator.last_error
        elif initiator.conv_start_ns == 0:
            success = False
            error_message = "SAGA authorization did not reach conversation phase"
    except Exception as exc:
        success = False
        error_message = str(exc)
    end_ns = time.perf_counter_ns()

    total_ns = max(0, end_ns - start_ns)
    llm_ns = init_local.total_run_ns + recv_local.total_run_ns
    if success and (init_local.call_count == 0 or recv_local.call_count == 0):
        success = False
        error_message = error_message or "SAGA task conversation aborted before completing turns"

    # SAGA auth covers pre-conversation Provider /access + mTLS + cert/sig/OTK/DH/token
    # exchange plus per-message token validity checks.
    pre_conv_auth_ns = (
        max(0, initiator.conv_start_ns - start_ns)
        if initiator.conv_start_ns > start_ns
        else total_ns
    )
    saga_auth_ns = min(total_ns, pre_conv_auth_ns + initiator.token_check_ns + receiver.token_check_ns)
    network_ns = max(0, total_ns - llm_ns - saga_auth_ns)

    total_ms = ns_to_ms(total_ns)
    llm_ms = ns_to_ms(llm_ns)
    saga_auth_ms = ns_to_ms(saga_auth_ns)
    network_ms = ns_to_ms(network_ns)
    provider_comm_ms = ns_to_ms(initiator.provider_comm_ns)

    status_code = initiator.last_status_code if initiator.last_status_code else (200 if success else 0)
    return {
        "latency_ms": round(total_ms, 4),
        "success": success,
        "status_code": status_code,
        "llm_ms": round(llm_ms, 4),
        "network_ms": round(network_ms, 4),
        "saga_auth_ms": round(saga_auth_ms, 4),
        "total_task_ms": round(total_ms, 4),
        "provider_comm_ms": round(provider_comm_ms, 4),
        "turns": init_local.call_count + recv_local.call_count,
        "error_message": error_message,
    }


def _build_local_agent(
    user_config: UserConfig,
    agent_name: str,
    llm_mode: str,
    mock_delay_ms: float,
) -> TimedLocalAgentWrapper:
    if llm_mode == "mock":
        return TimedLocalAgentWrapper(
            DeterministicCalendarMockAgent(user_config, delay_ms=mock_delay_ms)
        )
    if llm_mode == "gemini":
        if not os.getenv("GEMINI_API_KEY"):
            raise RuntimeError(
                "GEMINI_API_KEY environment variable must be set when using --llm-mode gemini."
            )
        idx = get_index_of_agent(user_config, agent_name)
        return TimedLocalAgentWrapper(
            get_agent(user_config, user_config.agents[idx].local_agent_config)
        )
    raise ValueError(f"Unsupported llm_mode: {llm_mode}")


def run_experiment2(
    config_path: Optional[str] = None,
    llm_mode: Optional[str] = None,
    measured_runs: Optional[int] = None,
    warmup_runs: Optional[int] = None,
    auto_start_services: bool = False,
    generate_plot: bool = True,
) -> Dict[str, Any]:
    """Execute Experiment 2 comparing Baseline vs. SAGA-enabled Raj <-> Emma tasks."""
    cfg = load_benchmark_config(config_path)
    exp_cfg = cfg["experiment2"]
    saga_cfg = cfg["saga"]
    paths_cfg = cfg["paths"]

    mode = llm_mode or exp_cfg.get("llm_mode", "mock")
    n_runs = int(measured_runs if measured_runs is not None else exp_cfg["measured_runs"])
    n_warmup = int(warmup_runs if warmup_runs is not None else exp_cfg["warmup_runs"])
    mock_delay_ms = float(exp_cfg.get("mock_llm_delay_ms", 0.0))
    agent_name = exp_cfg.get("agent_name", "calendar_agent")

    logger = setup_experiment_logger("experiment2", paths_cfg["logs_dir"])
    sampler = ResourceSampler()

    raj_cfg_path = str(resolve_path(exp_cfg["raj_config"]))
    emma_cfg_path = str(resolve_path(exp_cfg["emma_config"]))
    raj_cfg = UserConfig.load(raj_cfg_path, drop_extra_fields=True)
    emma_cfg = UserConfig.load(emma_cfg_path, drop_extra_fields=True)

    raj_idx = get_index_of_agent(raj_cfg, agent_name)
    emma_idx = get_index_of_agent(emma_cfg, agent_name)
    if raj_idx is None or emma_idx is None:
        raise ValueError(f"Could not find '{agent_name}' in Raj and Emma configs.")

    raj_workdir = os.path.join(ROOT_DIR, f"user/{raj_cfg.email}:{raj_cfg.agents[raj_idx].name}/")
    emma_workdir = os.path.join(ROOT_DIR, f"user/{emma_cfg.email}:{emma_cfg.agents[emma_idx].name}/")
    raj_material = get_agent_material(raj_workdir)
    emma_material = get_agent_material(emma_workdir)
    emma_aid = f"{emma_cfg.email}:{emma_cfg.agents[emma_idx].name}"

    csv_writer = BenchmarkCSVWriter(
        experiment_name=exp_cfg["name"],
        raw_dir=paths_cfg["raw_results_dir"],
        extra_columns=[
            "configuration",
            "llm_mode",
            "llm_ms",
            "network_ms",
            "saga_auth_ms",
            "total_task_ms",
            "provider_comm_ms",
            "turns",
            "system_cpu_percent",
            "process_cpu_percent",
            "process_rss_mb",
            "provider_cpu_percent",
            "provider_rss_mb",
            "error_message",
        ],
    )

    logger.info(
        "Starting Experiment 2: Raj <-> Emma (%s), llm_mode=%s, warmup=%d, runs=%d",
        agent_name,
        mode,
        n_warmup,
        n_runs,
    )

    with LocalSAGAServices(cfg, auto_start=auto_start_services, logger=logger):
        pre = preflight_check(cfg, require_mongo=True, require_ca=True, require_provider=True)
        if pre["errors"]:
            raise RuntimeError("Preflight check failed: " + "; ".join(pre["errors"]))

        # Build local agents for both configurations
        raj_local_base = _build_local_agent(raj_cfg, agent_name, mode, mock_delay_ms)
        emma_local_base = _build_local_agent(emma_cfg, agent_name, mode, mock_delay_ms)

        raj_local_saga = _build_local_agent(raj_cfg, agent_name, mode, mock_delay_ms)
        emma_local_saga = _build_local_agent(emma_cfg, agent_name, mode, mock_delay_ms)

        # ------------------------------------------------------------------
        # Configuration A: Baseline (Without SAGA authorization)
        # ------------------------------------------------------------------
        base_port = find_free_port("127.0.0.1")
        baseline_server = BaselinePlainSocketServer("127.0.0.1", base_port, emma_local_base)
        base_stop = threading.Event()
        base_ready = threading.Event()
        base_thread = threading.Thread(
            target=baseline_server.listen_until,
            args=(base_stop, base_ready),
            daemon=True,
        )
        base_thread.start()
        if not base_ready.wait(timeout=5.0):
            raise RuntimeError("Baseline TCP server failed to start.")

        try:
            for w in range(1, n_warmup + 1):
                logger.info("Baseline warmup %d/%d...", w, n_warmup)
                run_baseline_task(
                    "127.0.0.1",
                    base_port,
                    raj_local_base,
                    emma_local_base,
                    CONTROLLED_TASK_PROMPT,
                )

            base_totals: List[float] = []
            for run_idx in range(1, n_runs + 1):
                res = run_baseline_task(
                    "127.0.0.1",
                    base_port,
                    raj_local_base,
                    emma_local_base,
                    CONTROLLED_TASK_PROMPT,
                )
                snap = sampler.snapshot()
                csv_writer.record(
                    {
                        "experiment": exp_cfg["name"],
                        "parameter": f"baseline_no_saga_{mode}",
                        "configuration": "baseline_no_saga",
                        "llm_mode": mode,
                        "run": run_idx,
                        "timestamp": utc_timestamp_iso(),
                        **res,
                        "system_cpu_percent": snap.system_cpu_percent,
                        "process_cpu_percent": snap.process_cpu_percent,
                        "process_rss_mb": snap.process_rss_mb,
                        "provider_cpu_percent": snap.provider_cpu_percent,
                        "provider_rss_mb": snap.provider_rss_mb,
                    }
                )
                if res["success"]:
                    base_totals.append(res["total_task_ms"])
                logger.info(
                    "Baseline run=%d/%d success=%s total=%.2f ms (llm=%.2f ms, net=%.2f ms)",
                    run_idx,
                    n_runs,
                    res["success"],
                    res["total_task_ms"],
                    res["llm_ms"],
                    res["network_ms"],
                )
            b_stats = compute_latency_stats(base_totals)
            logger.info(
                "Baseline summary: mean=%.2f ms, median=%.2f ms, std=%.2f ms, p95=%.2f ms, p99=%.2f ms",
                b_stats["mean"],
                b_stats["median"],
                b_stats["std"],
                b_stats["p95"],
                b_stats["p99"],
            )
        finally:
            base_stop.set()
            base_thread.join(timeout=5.0)

        # ------------------------------------------------------------------
        # Configuration B: SAGA-enabled (Raj <-> Emma via SAGA protocol)
        # ------------------------------------------------------------------
        emma_agent = TimedReceivingAgent(
            workdir=emma_workdir,
            material=emma_material,
            local_agent=emma_local_saga,
        )
        raj_agent = TimedInitiatingAgent(
            workdir=raj_workdir,
            material=raj_material,
            local_agent=raj_local_saga,
        )

        # Verify Provider /certificate with Raj's real agent cert
        pre_mtls = preflight_check(
            cfg,
            require_mongo=False,
            require_ca=False,
            require_provider=True,
            client_cert=(raj_agent.workdir + "agent.crt", raj_agent.workdir + "agent.key"),
        )
        if pre_mtls["errors"]:
            raise RuntimeError("Provider mTLS check failed: " + "; ".join(pre_mtls["errors"]))

        saga_stop = threading.Event()
        saga_ready = threading.Event()
        saga_thread = threading.Thread(
            target=emma_agent.listen_until,
            args=(saga_stop, saga_ready),
            daemon=True,
        )
        saga_thread.start()
        if not saga_ready.wait(timeout=5.0):
            raise RuntimeError("Emma SAGA agent failed to start TLS listener.")

        try:
            for w in range(1, n_warmup + 1):
                logger.info("SAGA warmup %d/%d...", w, n_warmup)
                run_saga_task(
                    raj_agent,
                    emma_agent,
                    raj_local_saga,
                    emma_local_saga,
                    emma_aid,
                    CONTROLLED_TASK_PROMPT,
                )

            saga_totals: List[float] = []
            for run_idx in range(1, n_runs + 1):
                res = run_saga_task(
                    raj_agent,
                    emma_agent,
                    raj_local_saga,
                    emma_local_saga,
                    emma_aid,
                    CONTROLLED_TASK_PROMPT,
                )
                snap = sampler.snapshot()
                csv_writer.record(
                    {
                        "experiment": exp_cfg["name"],
                        "parameter": f"saga_enabled_{mode}",
                        "configuration": "saga_enabled",
                        "llm_mode": mode,
                        "run": run_idx,
                        "timestamp": utc_timestamp_iso(),
                        **res,
                        "system_cpu_percent": snap.system_cpu_percent,
                        "process_cpu_percent": snap.process_cpu_percent,
                        "process_rss_mb": snap.process_rss_mb,
                        "provider_cpu_percent": snap.provider_cpu_percent,
                        "provider_rss_mb": snap.provider_rss_mb,
                    }
                )
                if res["success"]:
                    saga_totals.append(res["total_task_ms"])
                logger.info(
                    "SAGA run=%d/%d success=%s total=%.2f ms (llm=%.2f ms, net=%.2f ms, saga_auth=%.2f ms)",
                    run_idx,
                    n_runs,
                    res["success"],
                    res["total_task_ms"],
                    res["llm_ms"],
                    res["network_ms"],
                    res["saga_auth_ms"],
                )
            s_stats = compute_latency_stats(saga_totals)
            logger.info(
                "SAGA summary: mean=%.2f ms, median=%.2f ms, std=%.2f ms, p95=%.2f ms, p99=%.2f ms",
                s_stats["mean"],
                s_stats["median"],
                s_stats["std"],
                s_stats["p95"],
                s_stats["p99"],
            )
        finally:
            saga_stop.set()
            saga_thread.join(timeout=5.0)

    result: Dict[str, Any] = {"raw_csv": csv_writer.output_path}
    if generate_plot:
        outputs = summarize_and_plot_experiment2(
            csv_path=csv_writer.output_path,
            processed_dir=resolve_path(paths_cfg["processed_results_dir"]),
            graphs_dir=resolve_path(paths_cfg["graphs_dir"]),
        )
        result.update(outputs)
        logger.info("Generated summary=%s and graph=%s", outputs["summary_csv"], outputs["graph_png"])

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run SAGA Experiment 2: Baseline vs. SAGA-enabled task completion time."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to benchmark_config.yaml")
    parser.add_argument(
        "--llm-mode",
        choices=["mock", "gemini"],
        default=None,
        help="LLM mode: 'mock' (deterministic local MongoDB tools) or 'gemini' (live Gemini API).",
    )
    parser.add_argument("--runs", type=int, default=None, help="Measured runs per configuration")
    parser.add_argument("--warmup", type=int, default=None, help="Warm-up runs per configuration")
    parser.add_argument(
        "--auto-start-services",
        action="store_true",
        help="Automatically start local CA and Provider if not already running.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip generating processed CSV and PNG graph.",
    )
    args = parser.parse_args()

    outputs = run_experiment2(
        config_path=args.config,
        llm_mode=args.llm_mode,
        measured_runs=args.runs,
        warmup_runs=args.warmup,
        auto_start_services=args.auto_start_services,
        generate_plot=not args.no_plot,
    )
    print("Experiment 2 completed:", outputs)


if __name__ == "__main__":
    main()
