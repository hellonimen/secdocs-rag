# secdocs-rag

A **Retrieval-Augmented Generation (RAG)** assistant that answers web security questions from a small knowledge base. It's built as a **LangGraph** state machine with **hybrid search** (BM25 + vector embeddings), **guardrails** against prompt injection, an **evaluation script**, and a **FastAPI** endpoint.

I built it to learn RAG and agent orchestration hands-on, with a security engineer's view of what can go wrong.

## How it works

```
START -> check_input --blocked----------------------> refuse -> END
              | ok
              v
          retrieve  (hybrid search: BM25 + embeddings, fused with RRF)
              v
           grade  ---no relevant / poisoned context--> refuse -> END
              | relevant
              v
          generate  (LLM answers ONLY from context, cites sources)  -> END
```

| Stage | What it does | Why |
|---|---|---|
| **Ingest** (`ingest.py`) | Splits markdown by `##` section, then into ~600-character chunks with a 100-character overlap | Keeps related sentences together, and a sentence on a chunk boundary still appears whole in one chunk |
| **Retrieve** (`retriever.py`) | Runs BM25 keyword search and cosine vector search, then merges them with **Reciprocal Rank Fusion** | BM25 catches exact terms like "HSTS"; vectors catch meaning like "stop clickjacking"; RRF needs no score tuning |
| **Grade** (`graph.py`) | Drops chunks below a relevance threshold, and drops chunks that contain injected instructions | Refusing beats answering from irrelevant or poisoned context |
| **Generate** (`graph.py`) | The LLM answers only from the context and cites `[source.md]`; the context is wrapped as untrusted data | Grounded answers, and less risk of the model following instructions hidden in documents |
| **Guardrails** (`guardrails.py`) | Blocks injection-style questions, empty questions and over-long questions before any retrieval | Cheap first line of defence |

**It runs with or without an API key.** With `OPENAI_API_KEY` set, it uses OpenAI embeddings (`text-embedding-3-small`) and `gpt-4o-mini` for answers. Without a key, it falls back to an offline hashing embedder and an extractive answer (the two best-matching sentences), so the tests and CI need no secrets.

## Evaluation

`python eval/run_eval.py` runs 13 questions: 10 answerable, 2 off-topic and 1 injection attack. Offline results, with no API key:

| Metric | Result |
|---|---|
| Retrieval hit rate (right document cited) | **9/10 (90%)** |
| Correct refusals (off-topic and attacks) | **3/3 (100%)** |
| Median latency | ~2 ms |

The one miss is *"Should I use innerHTML with user input?"*. The offline embedder matches words, so "user input" pulls in the SQL injection notes instead of XSS. Real semantic embeddings are meant to fix exactly this kind of miss, which is why both modes exist.

## Quick start

```bash
git clone https://github.com/hellonimen/secdocs-rag.git
cd secdocs-rag
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -v                  # 14 tests
python eval/run_eval.py    # evaluation report
```

Optional: copy `.env.example` to `.env` and set your OpenAI key, or set it in your shell, to use real embeddings and an LLM.

### Run the API

```bash
uvicorn secrag.api:app --reload
# open http://127.0.0.1:8000/docs and try POST /ask {"question": "What does HSTS do?"}
```

### Use your own documents

Put `.md` files in `docs/` (or point the `SECRAG_DOCS` environment variable at a folder) and restart.

## Tests (14)

- Chunking (headings kept, overlap correct)
- Retrieval returns the right document
- Guardrails block injection questions and detect poisoned text
- Full graph: answers with sources, refuses off-topic questions, refuses injection before retrieval
- **A poisoned document in the knowledge base is dropped, and the clean one is used instead**
- LLM path, using a fake chat model so CI needs no API key
- FastAPI `/ask` endpoint

## Limitations and next steps

- The injection guardrail is pattern-based, so a determined attacker can rephrase around it. A production system would add an LLM-based classifier and output checks.
- Next steps: a reranker (cross-encoder), a persistent vector database (pgvector or Chroma), LLM-as-judge answer evaluation, and multi-turn memory.

## License

MIT
