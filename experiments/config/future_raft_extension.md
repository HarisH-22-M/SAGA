# Future Extension: Genuine Distributed RAFT Provider Evaluation

## Why MongoDB Is Not Equated to RethinkDB RAFT

The current SAGA codebase (`saga/provider/provider.py`) uses **MongoDB** via `flask_pymongo` (`PyMongo`) with atomic single-document `find_one_and_update` operations on the `agents` collection.

Even when configured as a MongoDB Replica Set, MongoDB uses its own replication oplog and election protocol rather than RethinkDB's RAFT consensus architecture described in the SAGA research paper. Therefore, Experiment 3 in this repository explicitly benchmarks the **actual single-node MongoDB Provider** without mislabeling it as RAFT.

## Planned Multi-Container RAFT Extension

To evaluate genuine distributed consensus overhead and failover behavior in a future extension:

1. **RAFT-Capable Storage Backend**:
   - Deploy a multi-node RethinkDB cluster (e.g., 3 or 5 Docker containers on a dedicated Docker bridge network) or an equivalent RAFT-backed metadata store (e.g., etcd / CockroachDB) via Docker Compose.
2. **Provider Storage Adapter**:
   - Introduce an abstract Provider repository interface (`find_agent`, `atomic_pop_otk`, `register_agent`) so a separate `RethinkDBProvider` or `RaftProvider` subclass can be benchmarked without altering the original `saga/provider/provider.py`.
3. **Fault-Tolerance Scenarios**:
   - Measure steady-state `POST /access` and `POST /register_agent` throughput under 1, 3, and 5 consensus nodes.
   - Inject leader/follower container stops (`docker stop <node>`) mid-benchmark to measure failover recovery time and failed request counts.

