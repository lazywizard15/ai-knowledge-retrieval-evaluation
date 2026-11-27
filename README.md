# AI Knowledge & Retrieval Service

A FastAPI-based agentic retrieval and analytics service with deterministic local evaluation.

## Capabilities
- Hybrid information retrieval using word TF-IDF, character n-grams, LSA semantic vectors, query expansion, and deterministic reranking
- Source-aware retrieval with document IDs, confidence scores, citations, and out-of-domain abstention
- Coordinator agent that routes between retrieval, dataset-summary, and SQLite analytics tools
- Multi-tool plans for questions combining policy retrieval with structured analytics
- Session-scoped memory and auditable per-tool execution traces
- S3-compatible document-ingestion adapter with chunking for uploaded knowledge
- OpenAI-compatible generative path with deterministic grounded fallback when no API key is present
- Reproducible evaluation for routing accuracy, Hit@1/Hit@3, MRR@3, abstention, and latency

## Verified local results
- 9/9 automated tests passed
- 30 indexed policy documents
- 60 labeled retrieval queries: 98.33% Hit@1, 100% Hit@3, 0.9917 MRR@3
- 30 routing cases: 100% routing accuracy
- 12 out-of-domain questions: 100% abstention accuracy
- p95 local retrieval latency: ~4.1 ms

These are local results on the bundled deterministic benchmark, not production-scale claims.

## Run
```bash
pip install -r requirements.txt
PYTHONPATH=. pytest -q
PYTHONPATH=. python evaluate.py
uvicorn app.main:app --reload
```
