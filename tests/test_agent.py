from app.agent import AgenticCopilot
from app.knowledge_base import DOCS
from app.retrieval import HybridRetriever, chunk_text
from app.storage import S3CompatibleDocumentLoader
from app.tools import ToolRegistry


def make_agent():
    return AgenticCopilot(ToolRegistry(HybridRetriever(DOCS)))


def test_retrieval_route_returns_citations():
    out = make_agent().run("What happens after an SLA retry fails?")
    assert out["mode"] == "deterministic"
    assert out["trace"][0]["tool"] == "knowledge_search"
    assert out["citations"]
    assert out["citations"][0]["document_id"] == 1


def test_dataset_tool_route():
    out = make_agent().run("Give me the average of 10, 20, 30")
    assert out["trace"][0]["tool"] == "dataset_summary"
    assert out["trace"][0]["result"]["mean"] == 20.0


def test_sql_analytics_route():
    out = make_agent().run("What is the average resolution time for fraud incidents?")
    assert out["trace"][0]["tool"] == "incident_analytics"
    assert out["trace"][0]["result"]["metric"] == "average_resolution"
    assert out["trace"][0]["result"]["team"] == "fraud"


def test_multi_agent_plan():
    out = make_agent().run("What does SLA policy require and what is the SLA breach rate for identity incidents?")
    assert [x["tool"] for x in out["trace"]] == ["knowledge_search", "incident_analytics"]
    assert len(out["agents"]) == 2


def test_memory_tracks_session():
    agent = make_agent()
    agent.run("What is the audit logging policy?", session_id="abc")
    agent.run("What is the average resolution time?", session_id="abc")
    assert len(agent.memory.get("abc")) == 2


def test_unknown_query_abstains():
    out = make_agent().run("quantum banana wallpaper")
    assert "could not find" in out["answer"].lower()
    assert not out["citations"]


def test_hybrid_retrieval_ranks_idempotency_first():
    hits = HybridRetriever(DOCS).search("avoid duplicate charges when retrying payments", k=3)
    assert hits[0].index == 5


def test_chunking_preserves_overlap_and_content():
    text = " ".join(f"word{i}" for i in range(160))
    chunks = chunk_text(text, max_words=60, overlap_words=10)
    assert len(chunks) == 3
    assert chunks[0].split()[-10:] == chunks[1].split()[:10]


def test_s3_compatible_ingestion_adapter():
    class FakeStore:
        def get_text(self, bucket, key):
            assert bucket == "kb"
            assert key == "policy.txt"
            return "identity audit logging policy with tool invocation evidence"

    loaded = S3CompatibleDocumentLoader(FakeStore(), "kb").load("policy.txt")
    assert loaded.source == "s3://kb/policy.txt"
    assert loaded.chunks and "audit logging" in loaded.chunks[0]
