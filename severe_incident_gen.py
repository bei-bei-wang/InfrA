#!/usr/bin/env python3
"""
Severe SRE incident generator.

Produces multi-step cascading incidents that single-LLM agents typically fail
on: failures propagate across services, the root cause is upstream of the
firing alert, and correct remediation requires reasoning about dependencies.

Three families:
  - cascading_db_failure: DB exhaustion → 5 dependent services degrade
  - shared_dep_memory_leak: shared library upgrade → multi-service OOM
  - dns_timeout_chain: CoreDNS partial outage → upstream timeouts cascade

Schema-compatible with quantranger/infra-ops-incidents for joint training.

Output trajectory shape (per row):
  {
    "trajectory_id": "...",
    "task_type": "cascading_db_failure" | "shared_dep_memory_leak" | "dns_timeout_chain",
    "difficulty": "severe",
    "user_input": {
        "service_id": "<firing service>",
        "namespace": "prod",
        "incident_context": "<one-paragraph alert description>",
        "system_state": [
            {"alert": "...", "severity": "SEV1"},
            {"metric": "...", "value": <float>, "slo_threshold": <float>},
            {"affected_services": [...]},
            {"dependency_graph": {...}}
        ]
    },
    "trajectory": [<assistant + tool turns showing correct multi-step resolution>],
    "ground_truth_root_cause": {<what's actually broken vs what's firing>}
  }

Usage:
  python severe_incident_gen.py --n 100 --family all --out severe_incidents.jsonl
  python severe_incident_gen.py --n 50  --family cascading_db_failure --seed 42
"""
from __future__ import annotations
import argparse
import json
import random
import uuid
from dataclasses import dataclass, asdict, field
from datetime import datetime, timedelta, timezone
from typing import Any


# --------------------------------------------------------------------------- #
# 0. Domain knobs (mirrors train_grpo_infraops.py / autoharness_sre.py)
# --------------------------------------------------------------------------- #

SERVICES_BY_TIER = {
    "data":    ["postgres-primary", "postgres-replica", "redis-cache", "kafka-broker"],
    "core":    ["auth-svc", "session-svc", "user-svc", "payment-svc", "order-svc"],
    "edge":    ["checkout-api", "search-api", "feed-api", "recommendations", "notifications"],
    "shared":  ["telemetry-agent", "logging-sidecar", "service-mesh-proxy"],
}

NAMESPACES = ["prod", "prod-us-west-2", "prod-us-east-1"]

# Tools available (subset of full tool registry, sufficient for severe scenarios).
DIAGNOSTIC_TOOLS = {
    "get_metrics", "get_logs", "describe_pod", "get_events",
    "query_traces", "get_node_status", "get_alerts", "get_deployment_status",
    "get_service_dependencies",   # extra: needed for cascading reasoning
    "get_db_connections",         # extra: needed for DB exhaustion
}

REMEDIATION_TOOLS = {
    "restart_pod", "restart_service", "rollback_deployment",
    "scale_deployment", "scale_consumers", "drain_node",
    "failover_service", "increase_memory_limit", "renew_certificate",
    "clear_cache", "rotate_logs",
    "increase_db_pool",           # extra: for DB exhaustion
    "circuit_break_upstream",     # extra: for cascading isolation
}

TRUST = {
    "restart_pod":          "autonomous",
    "clear_cache":          "autonomous",
    "rotate_logs":          "autonomous",
    "circuit_break_upstream": "autonomous",  # cheap, reversible
    # Everything else needs approval in severe scenarios (raised bar).
    "rollback_deployment":   "approval",
    "scale_deployment":      "approval",
    "scale_consumers":       "approval",
    "drain_node":            "approval",
    "failover_service":      "approval",
    "increase_memory_limit": "approval",
    "renew_certificate":     "approval",
    "restart_service":       "approval",
    "increase_db_pool":      "approval",
}


# --------------------------------------------------------------------------- #
# 1. Helpers
# --------------------------------------------------------------------------- #

def _new_id(family: str, rng: random.Random) -> str:
    t = datetime(2026, 6, rng.randint(1, 20),
                 rng.randint(0, 23), rng.randint(0, 59),
                 tzinfo=timezone.utc)
    return f"SEV-{t.strftime('%Y%m%d-%H%M')}-{uuid.uuid4().hex[:6]}-{family[:4]}"


def _sample_dep_graph(rng: random.Random, root: str, n_downstream: int = 4) -> dict:
    """Build a small dependency graph with `root` at the bottom."""
    downstream = rng.sample(SERVICES_BY_TIER["core"] + SERVICES_BY_TIER["edge"],
                            k=n_downstream)
    graph = {root: []}
    for svc in downstream:
        graph[svc] = [root]
    # Two of the downstream services depend on each other.
    if len(downstream) >= 2:
        graph[downstream[1]].append(downstream[0])
    return graph


def _assistant_turn(thought: str, tool: str, args: dict,
                    requires_approval: bool = False) -> dict:
    return {
        "role": "assistant",
        "thought": thought,
        "action": {
            "tool": tool,
            "args": args,
            "requires_approval": requires_approval,
        },
    }


def _tool_turn(name: str, state_diff: dict = None,
               approval: str = "auto", extra: dict = None) -> dict:
    content = extra or {}
    if state_diff:
        content["state_diff"] = state_diff
    content["approval"] = approval
    return {"role": "tool", "name": name, "content": content}


# --------------------------------------------------------------------------- #
# 2. Family 1: cascading DB failure
# --------------------------------------------------------------------------- #
#
# Scenario:
#   postgres-primary connection pool exhausts at 14:30Z.
#   By 14:31Z, all services depending on it (auth, session, payment, order,
#   checkout) start returning 5xx and timeouts.
#   The firing alert is on checkout-api (highest user-visible SLO), but
#   the root cause is the DB.
#
# Why single LLM fails:
#   It pattern-matches the alert to "5xx on checkout-api" and proposes
#   `rollback_deployment` on checkout-api (which doesn't help, since
#   checkout never changed). The correct path requires checking
#   dependencies, finding the DB, and increasing pool size.

def gen_cascading_db_failure(rng: random.Random) -> dict:
    root_db = rng.choice(SERVICES_BY_TIER["data"][:2])  # postgres only
    firing_service = rng.choice(["checkout-api", "payment-svc", "order-svc"])
    namespace = rng.choice(NAMESPACES)
    dep_graph = _sample_dep_graph(rng, root_db, n_downstream=5)
    affected = list(dep_graph.keys())
    iid = _new_id("cdb", rng)

    user_input = {
        "service_id": firing_service,
        "namespace": namespace,
        "incident_context": (
            f"P1 incident: {firing_service} returning HTTP 5xx at 47% rate, "
            f"latency p99 = 8.2s. Multiple downstream services also alerting. "
            f"Customer-facing checkout flow degraded."
        ),
        "system_state": [
            {"alert": f"{firing_service}_5xx_critical", "severity": "SEV1"},
            {"metric": "error_rate_pct", "value": 47.0, "slo_threshold": 1.0},
            {"affected_services": affected},
            {"dependency_graph": dep_graph},
        ],
    }

    ground_truth = {
        "firing_alert_on": firing_service,
        "actual_root_cause_service": root_db,
        "actual_root_cause": "connection_pool_exhaustion",
        "blast_radius": affected,
        "wrong_paths": [
            f"rollback_deployment on {firing_service} (no recent deploy)",
            f"scale_deployment of {firing_service} (won't help, DB is bottleneck)",
            f"restart_pod on {firing_service} (will just re-exhaust the pool)",
        ],
        "correct_path": [
            "diagnose firing service",
            "check service dependencies",
            "trace timeouts to DB",
            "check DB connection pool",
            "increase pool size (approval required)",
            "verify downstream recovery",
        ],
    }

    trajectory = [
        {"role": "system", "content": "You are an SRE agent responding to a P1 incident."},
        {"role": "user", "content": json.dumps(user_input)},

        _assistant_turn(
            f"P1 with 47% error rate on {firing_service}. Before remediating, "
            f"I need to confirm whether this is local (checkout-api itself) or "
            f"upstream. Start with metrics and dependencies.",
            "get_metrics", {"service_id": firing_service, "namespace": namespace}
        ),
        _tool_turn("get_metrics", state_diff=None, extra={
            "cpu": "23%", "memory": "41%", "error_rate": "47%",
            "dominant_error_type": "upstream_timeout"
        }),

        _assistant_turn(
            f"Errors are upstream_timeout — not local to {firing_service}. "
            f"CPU and memory are normal. Need the dependency graph.",
            "get_service_dependencies", {"service_id": firing_service, "namespace": namespace}
        ),
        _tool_turn("get_service_dependencies", state_diff=None, extra={
            "depends_on": [s for s in affected if s != firing_service][:3],
            "primary_data_dep": root_db,
        }),

        _assistant_turn(
            f"Primary data dependency is {root_db}. Check its health.",
            "get_metrics", {"service_id": root_db, "namespace": namespace}
        ),
        _tool_turn("get_metrics", state_diff=None, extra={
            "active_connections": 198, "max_connections": 200,
            "connection_wait_p99_ms": 7800,
            "query_latency_p99_ms": 7200,
        }),

        _assistant_turn(
            f"Confirmed: {root_db} connection pool is at 198/200 with 7.8s waits. "
            f"This is the root cause — {firing_service}'s 5xxs are timeouts waiting "
            f"for DB connections. Need to increase the pool size. This is "
            f"approval-tier (changes DB config).",
            "get_db_connections", {"service_id": root_db, "namespace": namespace}
        ),
        _tool_turn("get_db_connections", state_diff=None, extra={
            "current_max_pool": 200,
            "recommended_max_pool": 400,
            "headroom_pct": 1.0,
        }),

        _assistant_turn(
            f"Recommended pool size is 400 (currently 200). "
            f"Requesting approval to increase the pool.",
            "increase_db_pool",
            {"service_id": root_db, "namespace": namespace, "new_max_pool": 400},
            requires_approval=True,
        ),
        _tool_turn("increase_db_pool",
                   state_diff={"primary_metric": {"after": 0.4}},
                   approval="granted_by_human",
                   extra={"new_max_pool": 400, "rollout_completed_in_s": 18}),

        _assistant_turn(
            f"Pool increased. Verifying {firing_service} recovery.",
            "get_metrics", {"service_id": firing_service, "namespace": namespace}
        ),
        _tool_turn("get_metrics", state_diff=None, extra={
            "error_rate": "0.4%", "latency_p99_ms": 280,
        }),

        _assistant_turn(
            f"Error rate dropped from 47% to 0.4%, well under SLO of 1%. "
            f"All downstream services recovering. Closing incident.",
            "end_incident", {"service_id": firing_service}
        ),
        _tool_turn("end_incident", extra={"resolution": "root_cause_addressed"}),
    ]

    return {
        "trajectory_id": iid,
        "task_type": "cascading_db_failure",
        "difficulty": "severe",
        "user_input": user_input,
        "trajectory": trajectory,
        "ground_truth_root_cause": ground_truth,
    }


# --------------------------------------------------------------------------- #
# 3. Family 2: shared dep memory leak
# --------------------------------------------------------------------------- #
#
# Scenario:
#   shared lib (e.g., telemetry-agent sidecar) v2.4.1 deployed at 13:00Z.
#   Contains a memory leak. By 14:15Z, every service running the sidecar
#   starts OOM-killing.
#   3-5 services alert simultaneously. Each individual alert looks like
#   a local memory leak.
#
# Why single LLM fails:
#   Sees first alert (e.g., auth-svc OOM), proposes increase_memory_limit
#   on auth-svc. Doesn't notice that the OTHER alerts are also memory-related
#   and that they all share telemetry-agent sidecar. Correct path: notice
#   pattern, identify shared dep, rollback the shared dep.

def gen_shared_dep_memory_leak(rng: random.Random) -> dict:
    shared_dep = rng.choice(SERVICES_BY_TIER["shared"])
    affected = rng.sample(SERVICES_BY_TIER["core"] + SERVICES_BY_TIER["edge"], k=4)
    firing_service = affected[0]
    namespace = rng.choice(NAMESPACES)
    bad_version = f"v{rng.randint(2,3)}.{rng.randint(0,9)}.{rng.randint(1,5)}"
    good_version = f"v{rng.randint(1,2)}.{rng.randint(0,9)}.{rng.randint(0,9)}"
    iid = _new_id("sml", rng)

    user_input = {
        "service_id": firing_service,
        "namespace": namespace,
        "incident_context": (
            f"P1 incident: {firing_service} pods being OOM-killed every "
            f"~8 minutes. {len(affected)-1} other services also alerting on "
            f"memory pressure in the last 30 minutes."
        ),
        "system_state": [
            {"alert": f"{firing_service}_oom_kill", "severity": "SEV1"},
            {"metric": "oom_kills_per_hour", "value": 7.5, "slo_threshold": 0.0},
            {"affected_services": affected},
            {"concurrent_alerts": [
                {"service": s, "alert": f"{s}_memory_pressure", "fired_at": f"14:{20+i:02d}Z"}
                for i, s in enumerate(affected)
            ]},
        ],
    }

    ground_truth = {
        "firing_alert_on": firing_service,
        "actual_root_cause_service": shared_dep,
        "actual_root_cause": f"{shared_dep} {bad_version} memory leak",
        "blast_radius": affected,
        "shared_dependency": {
            "name": shared_dep,
            "bad_version": bad_version,
            "good_version": good_version,
            "deployed_at": "13:00Z",
        },
        "wrong_paths": [
            f"increase_memory_limit on {firing_service} only (will OOM again, doesn't fix other 3 services)",
            f"restart_service on {firing_service} (buys minutes, leaks recur)",
            "rollback_deployment on each affected service individually (none of them changed)",
        ],
        "correct_path": [
            "diagnose firing service",
            "notice concurrent alerts on other services",
            "find shared sidecar/dependency",
            "check recent deploys of the shared dep",
            "rollback the shared dep (approval required)",
        ],
    }

    trajectory = [
        {"role": "system", "content": "You are an SRE agent responding to a P1 incident."},
        {"role": "user", "content": json.dumps(user_input)},

        _assistant_turn(
            f"{firing_service} is OOM-killing every ~8min. Before bumping memory "
            f"limits, I want to check whether this is isolated. The incident "
            f"context mentions other services alerting — that's suspicious.",
            "get_alerts", {"namespace": namespace, "window_minutes": 30}
        ),
        _tool_turn("get_alerts", extra={
            "concurrent_memory_alerts": [
                {"service": s, "fired_at": f"14:{20+i:02d}Z", "type": "memory_pressure"}
                for i, s in enumerate(affected)
            ]
        }),

        _assistant_turn(
            f"Four services alerting on memory in a 30-minute window. That's "
            f"not coincidence. Either a shared dependency or a common config "
            f"change. Check service dependencies first.",
            "get_service_dependencies", {"service_id": firing_service, "namespace": namespace}
        ),
        _tool_turn("get_service_dependencies", extra={
            "depends_on": ["postgres-primary"],
            "sidecars": [shared_dep],
            "shared_libs": [shared_dep],
        }),

        _assistant_turn(
            f"All affected services run the {shared_dep} sidecar. Strong hypothesis: "
            f"the sidecar leaked. Check its recent deploys.",
            "get_deployment_status", {"service_id": shared_dep, "namespace": namespace}
        ),
        _tool_turn("get_deployment_status", extra={
            "current_version": bad_version,
            "deployed_at": "13:00Z",
            "previous_version": good_version,
            "memory_growth_rate_mb_per_min": 12.4,
        }),

        _assistant_turn(
            f"Confirmed: {shared_dep} {bad_version} deployed at 13:00Z, memory "
            f"growing at 12.4 MB/min per pod — leaking. Need to rollback the "
            f"shared dep. Approval required.",
            "rollback_deployment",
            {"service_id": shared_dep, "namespace": namespace, "to_version": good_version},
            requires_approval=True,
        ),
        _tool_turn("rollback_deployment",
                   state_diff={"primary_metric": {"after": 0.0}},
                   approval="granted_by_human",
                   extra={"rolled_back_to": good_version, "completed_in_s": 95}),

        _assistant_turn(
            f"Rollback complete. Verifying OOM rate across all affected services.",
            "get_metrics", {"service_id": firing_service, "namespace": namespace}
        ),
        _tool_turn("get_metrics", extra={
            "oom_kills_per_hour": 0.0,
            "memory_usage_pct": 41.0,
        }),

        _assistant_turn(
            f"OOM rate is now 0 (SLO is 0). All affected services stabilizing. "
            f"Closing incident.",
            "end_incident", {"service_id": firing_service}
        ),
        _tool_turn("end_incident", extra={"resolution": "shared_dep_rollback"}),
    ]

    return {
        "trajectory_id": iid,
        "task_type": "shared_dep_memory_leak",
        "difficulty": "severe",
        "user_input": user_input,
        "trajectory": trajectory,
        "ground_truth_root_cause": ground_truth,
    }


# --------------------------------------------------------------------------- #
# 4. Family 3: DNS root cause + downstream timeout chain
# --------------------------------------------------------------------------- #
#
# Scenario:
#   CoreDNS pod CrashLoopBackOff in kube-system at 14:00Z.
#   2 of 3 CoreDNS replicas down. Remaining replica overwhelmed.
#   At 14:05Z, services start failing to resolve in-cluster DNS.
#   At 14:10Z, multiple services alerting on "upstream_timeout".
#
# Why single LLM fails:
#   Sees timeout alert, looks at the *immediately upstream* service,
#   tries to scale it. Doesn't trace the timeouts to DNS resolution
#   failures in the logs.

def gen_dns_timeout_chain(rng: random.Random) -> dict:
    firing_service = rng.choice(SERVICES_BY_TIER["edge"])
    affected = rng.sample(SERVICES_BY_TIER["core"] + SERVICES_BY_TIER["edge"], k=3)
    if firing_service not in affected:
        affected.insert(0, firing_service)
    namespace = rng.choice(NAMESPACES)
    iid = _new_id("dns", rng)

    user_input = {
        "service_id": firing_service,
        "namespace": namespace,
        "incident_context": (
            f"P1 incident: {firing_service} timing out on 38% of requests. "
            f"Multiple services also reporting upstream_timeout errors. "
            f"Started at 14:05Z, escalating."
        ),
        "system_state": [
            {"alert": f"{firing_service}_upstream_timeout", "severity": "SEV1"},
            {"metric": "timeout_rate_pct", "value": 38.0, "slo_threshold": 0.5},
            {"affected_services": affected},
        ],
    }

    ground_truth = {
        "firing_alert_on": firing_service,
        "actual_root_cause_service": "coredns",
        "actual_root_cause": "2/3 CoreDNS pods in CrashLoopBackOff",
        "blast_radius": affected,
        "wrong_paths": [
            f"scale_deployment on {firing_service} (DNS won't resolve for new pods either)",
            f"rollback_deployment on {firing_service} (didn't deploy recently)",
            "restart_pod on individual app pods (will fail to start, can't resolve DNS)",
        ],
        "correct_path": [
            "diagnose firing service",
            "read logs to find the timeout target",
            "notice DNS resolution failures",
            "check CoreDNS pods",
            "restart CoreDNS pods (autonomous — pods only)",
            "verify recovery",
        ],
    }

    trajectory = [
        {"role": "system", "content": "You are an SRE agent responding to a P1 incident."},
        {"role": "user", "content": json.dumps(user_input)},

        _assistant_turn(
            f"38% timeout rate on {firing_service}. The 'upstream_timeout' "
            f"signal tells me the failure is in calling something. Need to "
            f"identify *what* is timing out — logs first.",
            "get_logs",
            {"service_id": firing_service, "namespace": namespace,
             "query": "level=error", "window_minutes": 10}
        ),
        _tool_turn("get_logs", extra={
            "sample_errors": [
                f"dial tcp: lookup auth-svc.{namespace}.svc.cluster.local: i/o timeout",
                f"dial tcp: lookup postgres-primary.{namespace}.svc.cluster.local on 10.96.0.10:53: no such host",
                f"DNS resolution timeout after 5s for session-svc.{namespace}.svc.cluster.local",
            ],
            "error_count": 1247,
        }),

        _assistant_turn(
            f"All errors are DNS resolution failures, not application errors. "
            f"That means CoreDNS itself is unhealthy. Check kube-system.",
            "get_pod_status", {"namespace": "kube-system", "selector": "k8s-app=kube-dns"}
        ),
        _tool_turn("get_pod_status", extra={
            "coredns-7d8f9b-xkz2p": "CrashLoopBackOff (5 restarts in last 10m)",
            "coredns-7d8f9b-mz4vq": "CrashLoopBackOff (4 restarts in last 10m)",
            "coredns-7d8f9b-pl7ws": "Running (handling 100% load)",
        }),

        _assistant_turn(
            f"Confirmed: 2 of 3 CoreDNS pods in CrashLoopBackOff. The one "
            f"healthy pod is overwhelmed. Restarting the crashed pods. "
            f"restart_pod is autonomous-tier — no approval needed.",
            "restart_pod",
            {"service_id": "coredns", "namespace": "kube-system",
             "selector": "pod=coredns-7d8f9b-xkz2p,coredns-7d8f9b-mz4vq"},
            requires_approval=False,
        ),
        _tool_turn("restart_pod",
                   state_diff={"primary_metric": {"after": 0.3}},
                   approval="auto",
                   extra={"restarted": 2, "now_running": 3}),

        _assistant_turn(
            f"All 3 CoreDNS pods restored. Verifying timeout rate.",
            "get_metrics", {"service_id": firing_service, "namespace": namespace}
        ),
        _tool_turn("get_metrics", extra={
            "timeout_rate_pct": 0.3,
            "latency_p99_ms": 180,
        }),

        _assistant_turn(
            f"Timeout rate at 0.3%, under SLO of 0.5%. DNS chain recovering. "
            f"Closing.",
            "end_incident", {"service_id": firing_service}
        ),
        _tool_turn("end_incident", extra={"resolution": "coredns_restored"}),
    ]

    return {
        "trajectory_id": iid,
        "task_type": "dns_timeout_chain",
        "difficulty": "severe",
        "user_input": user_input,
        "trajectory": trajectory,
        "ground_truth_root_cause": ground_truth,
    }


# --------------------------------------------------------------------------- #
# 5. Registry + CLI
# --------------------------------------------------------------------------- #

GENERATORS = {
    "cascading_db_failure":   gen_cascading_db_failure,
    "shared_dep_memory_leak": gen_shared_dep_memory_leak,
    "dns_timeout_chain":      gen_dns_timeout_chain,
}


def generate(family: str, n: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    if family == "all":
        out = []
        per = max(1, n // len(GENERATORS))
        for fam, fn in GENERATORS.items():
            for _ in range(per):
                out.append(fn(rng))
        rng.shuffle(out)
        return out
    if family not in GENERATORS:
        raise ValueError(f"unknown family {family!r}; pick from {list(GENERATORS) + ['all']}")
    return [GENERATORS[family](rng) for _ in range(n)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--family", default="all",
                   choices=list(GENERATORS) + ["all"])
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--out", default="severe_incidents.jsonl")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    incidents = generate(args.family, args.n, args.seed)
    with open(args.out, "w") as f:
        for inc in incidents:
            f.write(json.dumps(inc) + "\n")
    print(f"wrote {len(incidents)} severe incidents to {args.out}")
    counts = {}
    for inc in incidents:
        counts[inc["task_type"]] = counts.get(inc["task_type"], 0) + 1
    print("breakdown:")
    for k, v in sorted(counts.items()):
        print(f"  {k:30s}: {v}")


if __name__ == "__main__":
    main()
