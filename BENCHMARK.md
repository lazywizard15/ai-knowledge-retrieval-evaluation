# Local Evaluation Results

Verified in the supplied project environment with `PYTHONPATH=. python evaluate.py`.

- Indexed policy documents: 30
- Routing cases: 30
- Routing accuracy: 100.0%
- Labeled retrieval queries: 60
- Retrieval Hit@1: 98.33%
- Retrieval Hit@3: 100.0%
- MRR@3: 0.9917
- Out-of-domain queries: 12
- Out-of-domain abstention accuracy: 100.0%
- Median local retrieval latency: ~3.1 ms
- p95 local retrieval latency: ~4.1 ms

These are deterministic local benchmark results on the bundled policy corpus, not production traffic or external benchmark claims.
