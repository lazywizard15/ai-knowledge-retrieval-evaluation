from __future__ import annotations
import sqlite3
import statistics
from typing import Any, Callable
from .retrieval import HybridRetriever

ToolFn = Callable[[dict[str, Any]], dict[str, Any]]


class AnalyticsStore:
    """SQLite-backed structured data source used by the analyst tool."""

    def __init__(self):
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(
            """
            CREATE TABLE incidents (
                id INTEGER PRIMARY KEY,
                severity TEXT NOT NULL,
                team TEXT NOT NULL,
                resolution_minutes REAL NOT NULL,
                sla_breached INTEGER NOT NULL
            );
            """
        )
        rows = [
            (1, "critical", "identity", 42, 1),
            (2, "high", "payments", 28, 0),
            (3, "medium", "identity", 61, 1),
            (4, "high", "fraud", 33, 0),
            (5, "critical", "fraud", 74, 1),
            (6, "low", "payments", 19, 0),
            (7, "medium", "fraud", 47, 0),
            (8, "high", "identity", 38, 1),
        ]
        self.conn.executemany("INSERT INTO incidents VALUES (?, ?, ?, ?, ?)", rows)
        self.conn.commit()

    def aggregate(self, metric: str, team: str | None = None) -> dict[str, Any]:
        where = " WHERE team = ?" if team else ""
        params = (team,) if team else ()
        if metric == "average_resolution":
            row = self.conn.execute(
                f"SELECT COUNT(*) AS count, ROUND(AVG(resolution_minutes), 2) AS value FROM incidents{where}",
                params,
            ).fetchone()
        elif metric == "sla_breach_rate":
            row = self.conn.execute(
                f"SELECT COUNT(*) AS count, ROUND(100.0 * AVG(sla_breached), 2) AS value FROM incidents{where}",
                params,
            ).fetchone()
        elif metric == "incident_count":
            row = self.conn.execute(
                f"SELECT COUNT(*) AS count, COUNT(*) AS value FROM incidents{where}", params
            ).fetchone()
        else:
            raise ValueError(f"unsupported metric: {metric}")
        return {"metric": metric, "team": team or "all", "count": row["count"], "value": row["value"]}


class ToolRegistry:
    def __init__(self, retriever: HybridRetriever, analytics: AnalyticsStore | None = None):
        self.retriever = retriever
        self.analytics = analytics or AnalyticsStore()
        self._tools: dict[str, ToolFn] = {
            "knowledge_search": self.knowledge_search,
            "dataset_summary": self.dataset_summary,
            "incident_analytics": self.incident_analytics,
        }

    @property
    def names(self) -> list[str]:
        return sorted(self._tools)

    def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name not in self._tools:
            raise KeyError(f"unknown tool: {name}")
        return self._tools[name](args)

    def knowledge_search(self, args: dict[str, Any]) -> dict[str, Any]:
        hits = self.retriever.search(str(args.get("query", "")), int(args.get("k", 3)))
        return {
            "hits": [
                {"text": h.text, "score": round(h.score, 4), "document_id": h.index}
                for h in hits
            ],
            "abstained": len(hits) == 0,
            "top_score": round(hits[0].score, 4) if hits else 0.0,
        }

    def dataset_summary(self, args: dict[str, Any]) -> dict[str, Any]:
        values = [float(x) for x in args.get("values", [])]
        if not values:
            return {"count": 0, "mean": None, "min": None, "max": None}
        return {
            "count": len(values),
            "mean": round(statistics.fmean(values), 4),
            "min": min(values),
            "max": max(values),
        }

    def incident_analytics(self, args: dict[str, Any]) -> dict[str, Any]:
        return self.analytics.aggregate(str(args["metric"]), args.get("team"))
