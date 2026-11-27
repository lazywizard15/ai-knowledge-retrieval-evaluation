from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Any
from .tools import ToolRegistry


@dataclass
class AgentAction:
    agent: str
    tool: str
    args: dict[str, Any]


class RetrievalAgent:
    name = "retrieval_agent"

    def plan(self, query: str) -> AgentAction:
        return AgentAction(self.name, "knowledge_search", {"query": query, "k": 3})


class DataAnalystAgent:
    name = "data_analyst_agent"

    TEAMS = ("identity", "fraud", "payments")

    def _team(self, query: str) -> str | None:
        q = query.lower()
        return next((t for t in self.TEAMS if t in q), None)

    def plan(self, query: str) -> AgentAction:
        q = query.lower()
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", query)]
        if nums and any(w in q for w in ("average", "mean", "minimum", "maximum", "summary")):
            return AgentAction(self.name, "dataset_summary", {"values": nums})
        if any(w in q for w in ("breach", "sla")):
            metric = "sla_breach_rate"
        elif any(w in q for w in ("resolution", "resolve", "minutes")):
            metric = "average_resolution"
        else:
            metric = "incident_count"
        return AgentAction(self.name, "incident_analytics", {"metric": metric, "team": self._team(query)})


class CoordinatorAgent:
    """Routes work between specialist agents and supports multi-step plans."""

    def __init__(self):
        self.retrieval = RetrievalAgent()
        self.analyst = DataAnalystAgent()

    def plan(self, query: str) -> list[AgentAction]:
        q = query.lower()
        analytical = any(
            w in q
            for w in (
                "average", "mean", "min", "max", "summary", "count", "rate", "breach",
                "resolution", "incidents", "dataset", "analytics", "trend"
            )
        )
        policy = any(
            w in q
            for w in (
                "policy", "require", "should", "what happens", "when", "why",
                "audit", "escalat", "retry", "ground", "priority"
            )
        )
        if analytical and policy:
            return [self.retrieval.plan(query), self.analyst.plan(query)]
        if analytical:
            return [self.analyst.plan(query)]
        return [self.retrieval.plan(query)]
