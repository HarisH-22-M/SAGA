"""Helpers to interact with the real SAGA CA, Provider, and MongoDB for benchmarks.

Uses isolated ``bench_*`` credentials under ``experiments/logs/bench_credentials/``
so existing user records (Raj, Emma, etc.) and ``saga/user/`` files remain untouched.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from pymongo import MongoClient

import saga.common.crypto as sc
import saga.config
from saga.ca.CA import get_SAGA_CA
from saga.local_agent import LocalAgent

from experiments.scripts.benchmark_utils import (
    PROJECT_ROOT,
    check_tcp_port,
    ensure_local_no_proxy,
    find_free_port,
    measure_time_ns,
    resolve_path,
)


class DeterministicLocalAgent(LocalAgent):
    """Deterministic LocalAgent for protocol overhead and mock-LLM benchmarking."""

    def __init__(
        self,
        max_turns: Optional[int] = None,
        delay_sec: float = 0.0,
        response_prefix: str = "ACK",
    ) -> None:
        self.task_finished_token = "<TASK_FINISHED>"
        self.max_turns = max_turns
        self.delay_sec = delay_sec
        self.response_prefix = response_prefix
        self.turn_counter = 0

    def run(
        self,
        query: str,
        initiating_agent: bool,
        agent_instance: "LocalAgent" = None,
        **kwargs,
    ) -> Tuple["LocalAgent", str]:
        if self.delay_sec > 0:
            time.sleep(self.delay_sec)
        self.turn_counter += 1
        if query == self.task_finished_token:
            return self, self.task_finished_token
        if self.max_turns is not None and self.turn_counter >= self.max_turns:
            return self, self.task_finished_token
        return self, f"{self.response_prefix}:{self.turn_counter}"


class LocalSAGAServices:
    """Context manager that ensures local CA and Provider servers are running."""

    def __init__(
        self,
        config: Dict[str, Any],
        auto_start: bool = False,
        logger=None,
    ) -> None:
        self.config = config
        self.auto_start = auto_start
        self.logger = logger
        self._ca_proc: Optional[subprocess.Popen] = None
        self._provider_proc: Optional[subprocess.Popen] = None

    def __enter__(self) -> "LocalSAGAServices":
        ensure_local_no_proxy()
        saga_cfg = self.config.get("saga", {})
        ca_endpoint = saga_cfg.get("ca_endpoint", "http://127.0.0.1:8000")
        provider_endpoint = saga_cfg.get("provider_endpoint", "https://127.0.0.1:5000")

        ca_host, ca_port = self._parse_host_port(ca_endpoint, 8000)
        prov_host, prov_port = self._parse_host_port(provider_endpoint, 5000)

        if not check_tcp_port(ca_host, ca_port):
            if not self.auto_start:
                raise RuntimeError(
                    f"CA server is not running at {ca_endpoint}. "
                    f"Start it with: cd saga/ca && python -m http.server {ca_port} "
                    f"(or pass --auto-start-services)."
                )
            ca_dir = PROJECT_ROOT / "saga" / "ca"
            if self.logger:
                self.logger.info("Starting local CA HTTP server on port %s...", ca_port)
            self._ca_proc = subprocess.Popen(
                [sys.executable, "-m", "http.server", str(ca_port), "--bind", ca_host],
                cwd=str(ca_dir),
                env=os.environ.copy(),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._wait_for_port(ca_host, ca_port, timeout=10.0, label="CA server")

        if not check_tcp_port(prov_host, prov_port):
            if not self.auto_start:
                raise RuntimeError(
                    f"SAGA Provider is not running at {provider_endpoint}. "
                    f"Start it with: cd saga/provider && python provider.py "
                    f"(or pass --auto-start-services)."
                )
            prov_dir = PROJECT_ROOT / "saga" / "provider"
            if self.logger:
                self.logger.info("Starting local SAGA Provider on port %s...", prov_port)
            self._provider_proc = subprocess.Popen(
                [sys.executable, "provider.py"],
                cwd=str(prov_dir),
                env=os.environ.copy(),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._wait_for_port(prov_host, prov_port, timeout=15.0, label="SAGA Provider")

        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for proc in (self._provider_proc, self._ca_proc):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()

    @staticmethod
    def _parse_host_port(url: str, default_port: int) -> Tuple[str, int]:
        host_port = url.split("://", 1)[-1].split("/", 1)[0]
        if ":" in host_port:
            host, port_s = host_port.split(":", 1)
            return host, int(port_s)
        return host_port, default_port

    @staticmethod
    def _wait_for_port(host: str, port: int, timeout: float, label: str) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if check_tcp_port(host, port, timeout=0.5):
                return
            time.sleep(0.2)
        raise TimeoutError(f"Timed out waiting for {label} on {host}:{port}")


def provision_benchmark_agent(
    uid: str,
    password: str,
    agent_name: str,
    base_dir: Path,
    provider_endpoint: str,
    ca_cert_path: str,
    num_one_time_keys: int = 1000,
    budget: int = 100000,
    port: Optional[int] = None,
    timeout: float = 15.0,
) -> Dict[str, Any]:
    """Register an isolated benchmark user + agent with the live SAGA Provider.

    Returns a dictionary containing the agent workdir, material dict, user cert/key
    paths, and measured registration timings.
    """
    ca = get_SAGA_CA()
    base_dir.mkdir(parents=True, exist_ok=True)
    user_dir = base_dir / "user_keys"
    user_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate user keys & certificate
    sk_u, pk_u = sc.generate_ed25519_keypair()
    custom_user_config = dict(saga.config.USER_DEFAULT_CONFIG)
    custom_user_config["COMMON_NAME"] = uid
    user_cert = ca.sign(public_key=pk_u, config=custom_user_config)
    user_key_base = str(user_dir / uid)
    sc.save_ed25519_keys(user_key_base, sk_u, pk_u)
    sc.save_x509_certificate(user_key_base, user_cert)

    user_cert_tuple = (f"{user_key_base}.crt", f"{user_key_base}.key")

    # 2. Register user with Provider
    with measure_time_ns() as reg_user_t:
        reg_resp = requests.post(
            f"{provider_endpoint}/register",
            json={
                "uid": uid,
                "password": password,
                "crt_u": base64.b64encode(
                    user_cert.public_bytes(sc.serialization.Encoding.PEM)
                ).decode("utf-8"),
            },
            verify=ca_cert_path,
            cert=user_cert_tuple,
            timeout=timeout,
        )
    if reg_resp.status_code != 201:
        raise RuntimeError(
            f"Benchmark user registration failed ({reg_resp.status_code}): {reg_resp.text}"
        )

    # 3. Fetch Provider cert
    cert_resp = requests.get(
        f"{provider_endpoint}/certificate",
        verify=ca_cert_path,
        cert=user_cert_tuple,
        timeout=timeout,
    )
    if cert_resp.status_code != 200:
        raise RuntimeError(f"Failed to fetch Provider certificate: {cert_resp.status_code}")
    provider_cert = sc.bytesToX509Certificate(base64.b64decode(cert_resp.json()["certificate"]))
    ca.verify(provider_cert)
    pk_prov = provider_cert.public_key()

    # 4. Login user to get JWT
    with measure_time_ns() as login_t:
        login_resp = requests.post(
            f"{provider_endpoint}/login",
            json={"uid": uid, "password": password},
            verify=ca_cert_path,
            cert=user_cert_tuple,
            timeout=timeout,
        )
    if login_resp.status_code != 200:
        raise RuntimeError(f"Benchmark user login failed ({login_resp.status_code}): {login_resp.text}")
    jwt_token = login_resp.json()["access_token"]

    # 5. Prepare agent cryptographic material
    aid = f"{uid}:{agent_name}"
    ip = "127.0.0.1"
    device = "localhost"
    agent_port = int(port if port is not None else find_free_port(ip))

    sk_a, pk_a = sc.generate_ed25519_keypair()
    custom_agent_config = dict(saga.config.AGENT_DEFAULT_CONFIG)
    custom_agent_config["COMMON_NAME"] = aid
    custom_agent_config["IP"] = ip
    agent_cert = ca.sign(public_key=pk_a, config=custom_agent_config)

    sac, pac = sc.generate_x25519_keypair()

    private_otks = []
    public_otks = []
    for _ in range(num_one_time_keys):
        sotk, otk = sc.generate_x25519_keypair()
        private_otks.append(sotk)
        public_otks.append(otk)

    otks_b64 = [
        base64.b64encode(
            k.public_bytes(
                encoding=sc.serialization.Encoding.Raw,
                format=sc.serialization.PublicFormat.Raw,
            )
        ).decode("utf-8")
        for k in public_otks
    ]
    sotks_b64 = [
        base64.b64encode(
            k.private_bytes(
                encoding=sc.serialization.Encoding.Raw,
                format=sc.serialization.PrivateFormat.Raw,
                encryption_algorithm=sc.serialization.NoEncryption(),
            )
        ).decode("utf-8")
        for k in private_otks
    ]

    dev_network_info = {"aid": aid, "device": device, "IP": ip, "port": agent_port}
    crypto_info = {
        "pk_a": pk_a.public_bytes(
            encoding=sc.serialization.Encoding.Raw,
            format=sc.serialization.PublicFormat.Raw,
        ),
        "pac": pac.public_bytes(
            encoding=sc.serialization.Encoding.Raw,
            format=sc.serialization.PublicFormat.Raw,
        ),
        "pk_prov": pk_prov.public_bytes(
            encoding=sc.serialization.Encoding.Raw,
            format=sc.serialization.PublicFormat.Raw,
        ),
    }

    block = {}
    block.update(dev_network_info)
    block.update(crypto_info)
    agent_sig = sk_u.sign(str(block).encode("utf-8"))

    otk_sigs_b64 = [
        base64.b64encode(
            sk_u.sign(
                k.public_bytes(
                    encoding=sc.serialization.Encoding.Raw,
                    format=sc.serialization.PublicFormat.Raw,
                )
            )
        ).decode("utf-8")
        for k in public_otks
    ]

    contact_rulebook = [{"pattern": "*", "budget": int(budget)}]
    application = {
        "aid": aid,
        "device": device,
        "IP": ip,
        "port": agent_port,
        "agent_cert": base64.b64encode(
            agent_cert.public_bytes(sc.serialization.Encoding.PEM)
        ).decode("utf-8"),
        "pac": base64.b64encode(
            pac.public_bytes(
                encoding=sc.serialization.Encoding.Raw,
                format=sc.serialization.PublicFormat.Raw,
            )
        ).decode("utf-8"),
        "otks": otks_b64,
        "contact_rulebook": contact_rulebook,
        "agent_sig": base64.b64encode(agent_sig).decode("utf-8"),
        "otk_sigs": otk_sigs_b64,
    }

    with measure_time_ns() as reg_agent_t:
        agent_resp = requests.post(
            f"{provider_endpoint}/register_agent",
            json={"uid": uid, "jwt": jwt_token, "application": application},
            verify=ca_cert_path,
            cert=user_cert_tuple,
            timeout=timeout,
        )

    if agent_resp.status_code != 201 or "stamp" not in agent_resp.json():
        raise RuntimeError(
            f"Benchmark agent registration failed ({agent_resp.status_code}): {agent_resp.text}"
        )

    stamp = agent_resp.json()["stamp"]
    material = dict(application)
    material.update(
        {
            "stamp": stamp,
            "crt_u": base64.b64encode(
                user_cert.public_bytes(sc.serialization.Encoding.PEM)
            ).decode("utf-8"),
            "secret_signing_key": base64.b64encode(
                sk_a.private_bytes(
                    encoding=sc.serialization.Encoding.Raw,
                    format=sc.serialization.PrivateFormat.Raw,
                    encryption_algorithm=sc.serialization.NoEncryption(),
                )
            ).decode("utf-8"),
            "sac": base64.b64encode(
                sac.private_bytes(
                    encoding=sc.serialization.Encoding.Raw,
                    format=sc.serialization.PrivateFormat.Raw,
                    encryption_algorithm=sc.serialization.NoEncryption(),
                )
            ).decode("utf-8"),
            "sotks": sotks_b64,
        }
    )

    agent_workdir = base_dir / saga.config.sanitize_aid(aid)
    agent_workdir.mkdir(parents=True, exist_ok=True)
    with open(agent_workdir / "agent.json", "w", encoding="utf-8") as fh:
        json.dump(material, fh, indent=2)

    return {
        "uid": uid,
        "aid": aid,
        "port": agent_port,
        "workdir": agent_workdir,
        "material": material,
        "user_cert_tuple": user_cert_tuple,
        "user_register_ms": reg_user_t.elapsed_ms,
        "user_login_ms": login_t.elapsed_ms,
        "agent_register_ms": reg_agent_t.elapsed_ms,
    }


def cleanup_benchmark_records(
    mongo_uri: str,
    uid_prefix: str,
    cred_dir: Optional[Path] = None,
) -> Dict[str, int]:
    """Delete only benchmark-created MongoDB records matching ``uid_prefix``."""
    client = MongoClient(mongo_uri, serverSelectionTimeoutMS=3000)
    db = client.get_default_database()
    users_res = db.users.delete_many({"uid": {"$regex": f"^{uid_prefix}"}})
    agents_res = db.agents.delete_many({"aid": {"$regex": f"^{uid_prefix}"}})
    client.close()

    if cred_dir is not None and cred_dir.exists():
        shutil.rmtree(cred_dir, ignore_errors=True)

    return {
        "users_deleted": users_res.deleted_count,
        "agents_deleted": agents_res.deleted_count,
    }

