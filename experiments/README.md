# SAGA Experimental Evaluation & Security Demos

This directory contains:
1. **The reproducible performance evaluation framework and 4 research benchmarks** (`config/`, `scripts/`, `benchmarks/`, `results/`, `graphs/`, `tests/`).
2. **The original SAGA attack-model demos and task scripts** (`adversary.py`, `schedule_meeting.py`, `expense_report.py`, `create_blogpost.py`, `hello_world.py`, `seed_tool_data.py`, `data/`), preserved intact.

---

## 1. Experimental Architecture

```text
experiments/
├── config/
│   ├── benchmark_config.yaml      # Centralized parameters for Experiments 1–4
│   └── future_raft_extension.md   # Design note for future multi-container RAFT extension
├── scripts/
│   ├── benchmark_utils.py         # perf_counter_ns timing, psutil sampling, CSV writer, preflight
│   ├── saga_client.py             # Isolated bench_* registration, local CA/Provider helper, deterministic agent
│   └── plot_results.py            # CSV validator, processed summary aggregator, 300-DPI graph generator
├── benchmarks/
│   ├── experiment1_token_overhead.py
│   ├── experiment2_task_completion.py
│   ├── experiment3_provider_throughput.py
│   ├── experiment4_agent_capacity.py
│   └── locustfile_provider.py     # Optional Locust load script for POST /access
├── results/
│   ├── raw/                       # Timestamped raw measurement CSVs (never overwritten)
│   └── processed/                 # Aggregated summary CSVs (mean, median, SD, p95, p99)
├── graphs/                        # 300-DPI evaluation PNG figures
├── logs/                          # Timestamped execution logs & ephemeral bench credentials
├── tests/                         # Pytest suite for framework & graph generation
└── requirements.txt               # Evaluation Python dependencies
```

### Existing SAGA Provider API Endpoints (Inspected from `saga/provider/provider.py`)
- `GET /` — Basic health endpoint (`"<h1>Hello, World!</h1>"`).
- `GET /certificate` — Returns base64-encoded Provider X.509 PEM certificate (mTLS required).
- `POST /register` — Registers a user (`uid`, `password`, `crt_u`), verifies `crt_u` against CA, stores bcrypt hash in MongoDB `users` collection.
- `POST /login` — Authenticates user credentials and issues a 24-hour JWT stored in `users.auth_tokens`.
- `POST /register_agent` — Verifies user JWT (consumed upon use), CA-signed `agent_cert`, Ed25519 `agent_sig`, `otks`/`otk_sigs`, `contact_rulebook`, signs the agent `card` into a Provider `stamp`, and inserts into MongoDB `agents`.
- `POST /access` — Authenticates initiating agent via mTLS `SSL_CLIENT_CERT`, checks target `contact_rulebook` budget, atomically decrements budget and pops 1 OTK via MongoDB `find_one_and_update`, returning target agent material + 1 OTK + `crt_u`.
- *Note*: `provider.py` does **not** implement `/lookup` or an OTK-refresh endpoint.

---

## 2. Installation (Windows 11)

Activate the existing virtual environment and install evaluation dependencies:

```powershell
cd C:\SAGA\saga
.\venv\Scripts\Activate.ps1
pip install -r experiments\requirements.txt
```

Required packages: `pandas`, `matplotlib`, `numpy`, `requests`, `locust`, `pytest`, `psutil`, `pyyaml`, `pymongo`.

---

## 3. Starting MongoDB, CA, and Provider

1. **Start MongoDB (Docker Desktop)**:
   ```powershell
   docker start saga-mongodb
   ```
2. **Start CA HTTP Server (Terminal 1)**:
   ```powershell
   cd C:\SAGA\saga\saga\ca
   ..\..\venv\Scripts\python.exe -m http.server 8000 --bind 127.0.0.1
   ```
3. **Start SAGA Provider (Terminal 2)**:
   ```powershell
   cd C:\SAGA\saga\saga\provider
   ..\..\venv\Scripts\python.exe provider.py
   ```
   *(If `http_proxy`/`https_proxy` are set in your shell, ensure `NO_PROXY=127.0.0.1,localhost` is set. The benchmark scripts configure `NO_PROXY` automatically and also support `--auto-start-services`.)*

---

## 4. Configuring & Running Experiments

Edit `experiments/config/benchmark_config.yaml` or pass CLI flags.

```powershell
# Experiment 1: Token quota (Qmax = 1, 5, 10, 20, 50, 100) vs protocol overhead
python -m experiments.benchmarks.experiment1_token_overhead --auto-start-services

# Experiment 2: Task completion time (Raj <-> Emma, deterministic mock mode)
python -m experiments.benchmarks.experiment2_task_completion --llm-mode mock --auto-start-services

# Experiment 2 with real Gemini API (requires GEMINI_API_KEY env var)
$env:GEMINI_API_KEY = "your-api-key"
python -m experiments.benchmarks.experiment2_task_completion --llm-mode gemini --auto-start-services

# Experiment 3: Provider throughput & latency under concurrency (1, 5, 10, 20, 50 clients)
python -m experiments.benchmarks.experiment3_provider_throughput --auto-start-services

# Experiment 4: Estimated supported agent capacity (from Experiment 3 throughput)
python -m experiments.benchmarks.experiment4_agent_capacity

# Regenerate all 300-DPI graphs and processed summaries from raw CSVs
python -m experiments.scripts.plot_results --experiment all
```

### Running Automated Tests
```powershell
pytest experiments/tests -v
```

---

## 5. Interpreting the Four Graphs

1. **`graphs/experiment1_token_overhead.png`**:
   - Plots `Qmax` (`1, 5, 10, 20, 50, 100`) vs. mean total SAGA protocol overhead (ms) with ±1 SD error bars for a 100-message workload.
   - Higher `Qmax` amortizes Provider `POST /access` calls, TLS 1.3 handshakes, and X25519/AES-GCM token issuance over more messages.
2. **`graphs/experiment2_task_completion.png`**:
   - Stacked bar comparison between Baseline (plain TCP without SAGA authorization) and SAGA-enabled execution using Raj and Emma's `calendar_agent` credentials and MongoDB calendar data.
   - Breaks total completion time into LLM/tool processing, network I/O, and SAGA authorization overhead, clearly tagged with `llm_mode` (`mock` vs `gemini`).
3. **`graphs/experiment3_provider_throughput.png`**:
   - Plots concurrent clients (`1, 5, 10, 20, 50`) against measured `POST /access` requests/sec (left axis) and p95 latency in ms (right axis) for the MongoDB-backed Provider.
4. **`graphs/experiment4_agent_capacity.png`**:
   - Plots calculated capacity estimates (`OTK issuance throughput × token lifetime in seconds`) for 1h, 6h, 12h, and 24h lifetimes.
   - **Assumptions**: Each agent requires 1 OTK per token lifetime (`assumption_otks_per_agent_per_lifetime = 1`), and Provider OTK issuance throughput remains sustainable over that window. Explicitly labeled as a calculated estimate, not directly measured simultaneous agents.

---

## 6. Paper Reproduction vs. Implementation Adaptations & Limitations

- **Reproduces paper concepts**:
  - **Experiment 1** directly exercises the existing `saga.config.Q_MAX` token quota mechanism inside `saga.agent.Agent.generate_token()` across multi-turn conversations.
  - **Experiment 2** runs the existing Raj & Emma `calendar_agent` task (`schedule_meeting.py` prompt & MongoDB calendar), adding a deterministic mock-LLM mode to isolate protocol overhead without Gemini rate/cost variance.
- **Adaptations of this codebase**:
  - **Experiment 3** benchmarks the actual single-node **MongoDB** Flask Provider (`POST /access`) rather than the paper's geo-distributed RethinkDB RAFT setup (see `config/future_raft_extension.md`). Because `provider.py` has no OTK-refresh endpoint, throughput reflects `POST /access` OTK issuance.
  - **Experiment 4** computes analytical capacity bounds from the locally measured Windows 11 Provider throughput.
- **Limitations**:
  - Single-machine localhost loopback removes WAN network RTT and cross-region TLS latency.
  - `saga/agent.py` invalidates tokens when `<TASK_FINISHED>` is sent, so `Qmax` amortization in Experiment 1 applies across multi-message sessions before `<TASK_FINISHED>`.

---

## 7. Original Attacker Models (`adversary.py`)

How to recreate the attacks showcased in the paper:

- **A1–A4, A6, A8**:
  - Benign: `python adversary.py listen ../user_configs/bob.yaml <ID>` (use `candice.yaml` for A6)
  - Malicious: `python adversary.py query ../user_configs/mallory.yaml ../user_configs/bob.yaml <ID>`
- **A5**:
  - Benign: `python adversary.py listen ../user_configs/bob.yaml None 5`
  - Malicious: `python adversary.py query ../user_configs/alice.yaml ../user_configs/bob.yaml 5 ../user_configs/mallory.yaml`
- **A7**: Prevented by Human Verification service deployed at the Provider.
