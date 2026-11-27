from __future__ import annotations
import json
import time
from dataclasses import dataclass, field
from typing import Any
from .agents import CoordinatorAgent
from .llm import OpenAICompatibleClient
from .memory import MemoryTurn, SessionMemory
from .tools import ToolRegistry


@dataclass
class AgentTrace:
    steps: list[dict[str, Any]] = field(default_factory=list)


class AgenticCopilot:
    def __init__(
        self,
        tools: ToolRegistry,
        llm: OpenAICompatibleClient | None = None,
        memory: SessionMemory | None = None,
    ):
        self.tools = tools
        self.llm = llm or OpenAICompatibleClient()
        self.memory = memory or SessionMemory()
        self.coordinator = CoordinatorAgent()

    def plan(self, query: str) -> list[dict[str, Any]]:
        return [
            {"agent": a.agent, "tool": a.tool, "args": a.args}
            for a in self.coordinator.plan(query)
        ]

    def run(self, query: str, session_id: str = "default") -> dict[str, Any]:
        started = time.perf_counter()
        trace = AgentTrace()
        plan = self.plan(query)
        evidence: list[dict[str, Any]] = []
        for step in plan:
            t0 = time.perf_counter()
            result = self.tools.call(step["tool"], step["args"])
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)
            trace.steps.append({**step, "result": result, "latency_ms": elapsed_ms})
            evidence.append({"agent": step["agent"], "tool": step["tool"], "result": result})

        history = self.memory.get(session_id)
        prompt = (
            f"Question: {query}\n"
            f"Conversation history: {json.dumps(history[-3:])}\n"
            f"Tool evidence: {json.dumps(evidence)}"
        )
        if self.llm.available():
            answer = self.llm.complete(prompt)
            mode = "generative"
        else:
            answer = self._fallback_answer(evidence)
            mode = "deterministic"

        tools_used = [x["tool"] for x in trace.steps]
        self.memory.add(session_id, MemoryTurn(query=query, answer=answer, tools=tools_used))
        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        citations = []
        for step in trace.steps:
            for hit in step.get("result", {}).get("hits", []):
                citations.append({"document_id": hit["document_id"], "score": hit["score"]})
        return {
            "answer": answer,
            "mode": mode,
            "session_id": session_id,
            "agents": [x["agent"] for x in trace.steps],
            "trace": trace.steps,
            "citations": citations,
            "latency_ms": latency_ms,
        }

    @staticmethod
    def _fallback_answer(evidence: list[dict[str, Any]]) -> str:
        if not evidence:
            return "No evidence found."
        chunks: list[str] = []
        for item in evidence:
            result = item["result"]
            if "hits" in result:
                if result["hits"]:
                    chunks.extend(hit["text"] for hit in result["hits"][:2])
            else:
                chunks.append(json.dumps(result, sort_keys=True))
        return " ".join(chunks) if chunks else "I could not find relevant evidence in the available tools."
