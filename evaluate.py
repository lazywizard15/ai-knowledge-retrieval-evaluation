from __future__ import annotations
import json
import statistics
import time
from app.agent import AgenticCopilot
from app.knowledge_base import DOCS
from app.retrieval import HybridRetriever
from app.tools import ToolRegistry

TOPIC_QUERIES = [
    (0, ["audit log identity decisions", "record every identity tool invocation", "immutable identity decision trail"]),
    (1, ["what happens after SLA retries fail", "escalate exhausted retry attempts", "on call escalation after retry policy"]),
    (2, ["route urgent incidents by workload", "severity workload service owner routing", "how are high priority incidents assigned"]),
    (3, ["AI answer should abstain without evidence", "ground policy answers in retrieved sources", "low confidence operational answer behavior"]),
    (4, ["critical fraud alert triage evidence", "auditable fraud decision rationale", "immediate response for severe fraud alerts"]),
    (5, ["prevent duplicate payment retries", "idempotency keys for transfer retry", "retry payment without duplicate charge"]),
    (6, ["metadata for identity verification failures", "root cause details for failed identity checks", "preserve provider codes on identity failure"]),
    (7, ["observability for production AI tool calls", "record model latency retrieval evidence errors", "what telemetry should AI services capture"]),
    (8, ["balance incident urgency and team load", "critical deadline versus workload assignment", "route equal incidents to lower active load"]),
    (9, ["redact customer data before external LLM", "do not send secrets in prompts", "tokenize regulated identifiers for model providers"]),
    (10, ["evaluate model changes before release", "regression set for groundedness latency cost", "AI release evaluation metrics"]),
    (11, ["prefer fresh documents in search", "flag stale policy knowledge", "source timestamps when retrieval sources conflict"]),
    (12, ["prompt injection inside retrieved documents", "untrusted documents cannot override system rules", "protect tool permissions from injected text"]),
    (13, ["dead letter queue after retry limit", "background job exhausted retries", "failed queue payload correlation id"]),
    (14, ["API rate limit backoff circuit breaker", "provider outage repeated errors", "transient external API failures policy"]),
    (15, ["store uploaded knowledge artifacts", "versioned object storage checksum tenant", "metadata for uploaded workflow files"]),
    (16, ["role based access for admin actions", "elevated permission delete knowledge source", "protect model credential changes"]),
    (17, ["rollback failed deployment health checks", "previous known good release", "post deploy validation rollback"]),
    (18, ["human approval before risky automated action", "refund workflow manual approval threshold", "high impact action needs reviewer"]),
    (19, ["data retention for audit events", "expire ephemeral traces", "compliance retention period operational records"]),
]
RETRIEVAL_CASES = [(q, idx) for idx, queries in TOPIC_QUERIES for q in queries]

ROUTING_CASES = [
    ("What is the audit logging policy for identity workflows?", ("knowledge_search",)),
    ("What happens after SLA retries fail?", ("knowledge_search",)),
    ("Why should low confidence AI answers abstain?", ("knowledge_search",)),
    ("How do we prevent duplicate payment retries?", ("knowledge_search",)),
    ("What should be recorded for model observability?", ("knowledge_search",)),
    ("How should prompt injection in documents be handled?", ("knowledge_search",)),
    ("What is the dead letter queue policy?", ("knowledge_search",)),
    ("When do risky actions need human approval?", ("knowledge_search",)),
    ("What are the data retention rules?", ("knowledge_search",)),
    ("How should API outages be handled?", ("knowledge_search",)),
    ("Average of 10, 20, 30", ("dataset_summary",)),
    ("Give me the mean of 2 4 8", ("dataset_summary",)),
    ("Summary of 3 9 12", ("dataset_summary",)),
    ("Maximum of 4 10 6", ("dataset_summary",)),
    ("Minimum of 7 5 11", ("dataset_summary",)),
    ("Average resolution time for identity incidents", ("incident_analytics",)),
    ("SLA breach rate for fraud incidents", ("incident_analytics",)),
    ("Count payments incidents", ("incident_analytics",)),
    ("How many identity incidents are there?", ("incident_analytics",)),
    ("Resolution minutes for fraud", ("incident_analytics",)),
    ("Incident count for payments", ("incident_analytics",)),
    ("Average resolution for all incidents", ("incident_analytics",)),
    ("SLA policy and breach rate for identity incidents", ("knowledge_search", "incident_analytics")),
    ("What does retry policy require and how many payments incidents exist?", ("knowledge_search", "incident_analytics")),
    ("Explain routing policy and average fraud resolution time", ("knowledge_search", "incident_analytics")),
    ("Audit policy plus count identity incidents", ("knowledge_search", "incident_analytics")),
    ("Human approval policy and SLA breach rate for fraud", ("knowledge_search", "incident_analytics")),
    ("Data retention policy and average payment resolution time", ("knowledge_search", "incident_analytics")),
    ("Prompt injection policy and count fraud incidents", ("knowledge_search", "incident_analytics")),
    ("API retry policy and SLA breach rate for payments", ("knowledge_search", "incident_analytics")),
]
OOD_QUERIES = [
    "best recipe for sourdough bread", "who won the world cup", "guitar chord progression",
    "quantum banana wallpaper", "weather tomorrow", "how to repair a bicycle chain",
    "renaissance painting styles", "cheap flights to tokyo", "basketball shooting form",
    "garden tomato fertilizer", "history of jazz saxophone", "mountain hiking boots",
]

def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(p * len(ordered)))
    return ordered[idx]

def main():
    retriever = HybridRetriever(DOCS)
    agent = AgenticCopilot(ToolRegistry(retriever))
    route_correct = 0
    route_latencies = []
    for query, expected_tools in ROUTING_CASES:
        t0 = time.perf_counter()
        out = agent.run(query, session_id="eval")
        route_latencies.append((time.perf_counter() - t0) * 1000)
        actual = tuple(x["tool"] for x in out["trace"])
        route_correct += int(actual == expected_tools)
    hit1 = hit3 = 0
    reciprocal_ranks = []
    retrieval_latencies = []
    for query, expected_doc in RETRIEVAL_CASES:
        t0 = time.perf_counter()
        hits = retriever.search(query, k=3)
        retrieval_latencies.append((time.perf_counter() - t0) * 1000)
        ids = [h.index for h in hits]
        hit1 += int(bool(ids) and ids[0] == expected_doc)
        hit3 += int(expected_doc in ids)
        reciprocal_ranks.append(1.0 / (ids.index(expected_doc) + 1) if expected_doc in ids else 0.0)
    abstained = sum(int(not retriever.search(query, k=3)) for query in OOD_QUERIES)
    result = {
        "indexed_documents": len(DOCS),
        "routing_cases": len(ROUTING_CASES),
        "routing_accuracy": round(route_correct / len(ROUTING_CASES), 4),
        "retrieval_cases": len(RETRIEVAL_CASES),
        "retrieval_hit_at_1": round(hit1 / len(RETRIEVAL_CASES), 4),
        "retrieval_hit_at_3": round(hit3 / len(RETRIEVAL_CASES), 4),
        "retrieval_mrr_at_3": round(statistics.fmean(reciprocal_ranks), 4),
        "ood_cases": len(OOD_QUERIES),
        "ood_abstention_accuracy": round(abstained / len(OOD_QUERIES), 4),
        "retrieval_median_local_ms": round(statistics.median(retrieval_latencies), 3),
        "retrieval_p95_local_ms": round(percentile(retrieval_latencies, 0.95), 3),
        "agent_median_local_ms": round(statistics.median(route_latencies), 3),
    }
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
