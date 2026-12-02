# secdocs-rag

A **Retrieval-Augmented Generation (RAG)** assistant that answers web security questions from a small knowledge base, plus a **structured extraction** pipeline that turns security advisories (Markdown, text or PDF) into **validated JSON**.

- RAG: a **LangGraph** state machine with **hybrid search** (BM25 + a persistent **FAISS** vector index), **guardrails** against prompt injection, an evaluation script and a **FastAPI** endpoint.
- Extraction: an LLM fills a schema through **structured output**, then **Pydantic** validation decides what is trusted. Bad or missing values are flagged, never passed on silently.

Everything runs **offline without an API key**: tests and CI use no secrets. With `OPENAI_API_KEY` set, the same code uses OpenAI embeddings and `gpt-4o-mini`.

I built it to learn RAG, vector databases and LLM extraction hands-on, with a security engineer's view of what can go wrong.

## Architecture

```
                       docs/*.md, *.pdf
                              |
                    ingest.py (chunk by section, 600 chars, 100 overlap)
                              |
             +----------------+-----------------+
             v                                  v
     BM25 keyword index              FAISS IndexFlatIP (vectorstore.py)
                                     saved to .index/, rebuilt when the
                                     docs or the embedder change
             +----------------+-----------------+
                              v
                Reciprocal Rank Fusion (retriever.py)
                              |
RAG  (POST /ask)              v
START -> check_input --blocked--------------------------> refuse -> END
              | ok
          retrieve -> grade --no relevant / poisoned context--> refuse -> END
                        | relevant
                    generate (answers only from context, cites sources) -> END


EXTRACTION  (POST /extract)
advisory (.md/.txt/.pdf) -> extractor -------------> RawFinding -> post-process -> validate -> JSON + errors
                            LLM structured output    (loose)      severity words   strict
                            or offline rules                       + CWE format     Pydantic schema
```

## How it works

### RAG

| Stage | What it does | Why |
|---|---|---|
| **Ingest** (`ingest.py`) | Splits Markdown by `##` section, then into ~600-character chunks with a 100-character overlap. PDFs are read page by page with `pypdf`. | Keeps related sentences together, and a sentence on a chunk boundary still appears whole in one chunk |
| **Vector store** (`vectorstore.py`) | Normalised embeddings go into a FAISS `IndexFlatIP`, so inner product = cosine similarity. The index and chunk metadata are saved to `.index/` with a fingerprint (SHA-256 of the docs folder + embedder name). | Restarts load the index from disk instead of re-embedding. Changing a document or switching embedder triggers an automatic rebuild |
| **Retrieve** (`retriever.py`) | BM25 keyword search and FAISS vector search, merged with **Reciprocal Rank Fusion** | BM25 catches exact terms like "HSTS"; vectors catch meaning like "stop clickjacking"; RRF needs no score tuning |
| **Grade** (`graph.py`) | Drops chunks below a relevance threshold, and drops chunks that contain injected instructions | Refusing beats answering from irrelevant or poisoned context |
| **Generate** (`graph.py`) | The LLM answers only from the context and cites `[source.md]`; the context is wrapped as untrusted data | Grounded answers, and less risk of the model following instructions hidden in documents |
| **Guardrails** (`guardrails.py`) | Blocks injection-style questions, empty questions and over-long questions before any retrieval | Cheap first line of defence |

`IndexFlatIP` is exact (brute-force) search. That is the right choice for a few thousand chunks and gives exactly the scores of the earlier NumPy version (a test checks this). For millions of vectors, an approximate index (IVF or HNSW) could sit behind the same `FaissVectorStore` class.

### Structured extraction (`extract.py`)

Schema (`SecurityFinding`): `title`, `severity` (enum: low / medium / high / critical), `cwe_id` (optional, must match `CWE-\d+`), `affected_component`, `summary`, `remediation`. Unknown fields are rejected.

1. **Extract into a loose schema.** With a key, `ChatOpenAI(...).with_structured_output(RawFinding)` fills a schema where every field is an optional string. The prompt says to copy facts only, use null rather than guess, and treat the document as untrusted data. Without a key, rule-based extraction fills the same schema from labels (`Severity: High`), section headings (`## Remediation`) and regex.
2. **Post-process.** Normalise severity words (`Moderate` -> medium, `Important` -> high, `Informational` -> low) and CVSS scores (`CVSS v3.1 base score: 9.1` -> critical) using the CVSS v3 bands. Normalise CWE formats (`CWE 1427`, `cwe_89` -> `CWE-…`). Strip an `Advisory:` title prefix.
3. **Validate strictly.** Any field that fails the schema is set to null and explained in `errors`, for example `cwe_id: String should match pattern '^CWE-\d+$' (got 'CWE-XSS')` or `severity: missing (the document does not state it)`. The result says `valid: false` so a person can review it.

The design choice: the LLM is never the final authority. Its output goes through the same normalisation and validation as the rule-based output, so a made-up severity word or a malformed CWE is caught the same way.

## Evaluation

Real numbers from `python eval/run_eval.py` and `python eval/run_extraction_eval.py` in **offline mode** (no API key), Python 3.11, after the FAISS change. Latency depends on the machine.

### RAG (13 questions: 10 answerable, 2 off-topic, 1 injection attack)

| Metric | Result |
|---|---|
| Retrieval hit rate (right document cited) | **9/10 (90%)** |
| Correct refusals (off-topic and attacks) | **3/3 (100%)** |
| Median latency per question | 1.8 ms |

These are the same hit rate and refusals as before the FAISS switch. The one miss is still *"Should I use innerHTML with user input?"*: the offline embedder matches words, so "user input" pulls in the SQL injection notes instead of XSS. Real semantic embeddings are meant to fix that kind of miss.

### Extraction (offline rule-based extractor)

Scoring: severity and CWE must match exactly; title and component must match ignoring case; summary and remediation need token F1 ≥ 0.8 against the expected text.

| Metric | Development set (8 docs) | Held-out set (3 docs) |
|---|---|---|
| Field-level accuracy | **47/48 (97.9%)** | **8/18 (44.4%)** |
| Schema-valid rate | 6/8 (75%) | 0/3 (0%) |
| Validity matched expected | 8/8 | 0/3 |
| Median latency per document | 0.2 ms | 0.1 ms |

Read these two columns together:

- **Development set** (`eval/extraction/`, including a PDF and edge cases): an `Informational` severity, a CVSS-only severity, a `CWE 1427` format, a missing CWE, an invalid `CWE-XSS`, and a prose advisory with no severity. The rules were written while looking at these documents, so 97.9% is optimistic. Two of them are *meant* to fail validation, which is why the schema-valid rate is 75%. Both were correctly flagged.
- **Held-out set** (`eval/extraction/holdout/`): written *after* the rules were frozen, in layouts the rules had never seen (a Markdown table, `Priority: P1 - urgent`, severity stated in a sentence). The offline rules only get 44.4%. Validation still did its job: all three were marked invalid with the missing fields listed, instead of being accepted as complete.

That gap is the honest argument for the LLM path, which handles unseen layouts. The LLM mode has not been evaluated yet (it needs an API key). Run `run_extraction_eval.py` with `OPENAI_API_KEY` set to measure it.

## Quick start

```bash
git clone https://github.com/hellonimen/secdocs-rag.git
cd secdocs-rag
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -v                              # 61 tests
python eval/run_eval.py                # RAG evaluation
python eval/run_extraction_eval.py     # extraction evaluation
```

Optional: copy `.env.example` to `.env` and set your OpenAI key, or set it in your shell, to use real embeddings, an LLM for answers and LLM extraction.

### Run the API

```bash
uvicorn secrag.api:app --reload
# open http://127.0.0.1:8000/docs
# POST /ask       {"question": "What does HSTS do?"}
# POST /extract   form field "text", or upload a .md/.txt/.pdf as "file"
```

```bash
curl -F "file=@eval/extraction/07-csrf-settings.pdf" http://127.0.0.1:8000/extract
```

### Use your own documents

Put `.md` or `.pdf` files in `docs/` (or point the `SECRAG_DOCS` environment variable at a folder) and restart. The FAISS index in `.index/` is rebuilt automatically because the folder's fingerprint changed.

## Tests (61)

- **Chunking and ingestion:** headings kept, overlap correct, PDF text extracted, PDFs included in `load_docs`
- **FAISS vector store:** cosine scores and top hits identical to the previous NumPy implementation; hybrid top results unchanged; save then load gives identical results; editing the docs folder triggers a rebuild; switching embedder triggers a rebuild
- **Retrieval and guardrails:** right document returned; injection questions blocked; poisoned text detected
- **Full graph:** answers with sources, refuses off-topic questions, refuses injection before retrieval, drops a poisoned document, LLM path with a fake chat model
- **Extraction schema and validation:** valid findings accepted; bad severity, bad CWE and unknown fields rejected; severity and CWE normalisation (including CVSS scores); invalid fields nulled and reported; missing fields reported
- **Extractors:** offline extractor on every sample (validity, error fields, severity, CWE); LLM path with a stubbed structured-output model, including a made-up severity word being flagged
- **API:** `/ask`, and `/extract` with text, PDF upload, validation errors, empty input and an unsupported file type

## Limitations

- The injection guardrail is pattern-based, so a determined attacker can rephrase around it. A production system would add an LLM-based classifier and output checks.
- The offline extractor is brittle on unfamiliar layouts (44.4% field accuracy on the held-out set). It exists so the pipeline and tests run without a key, not as the production extractor.
- The extraction sets are small (8 + 3 documents) and I wrote them for this repo, so the numbers show behaviour, not general accuracy.
- PDF support reads text-based PDFs only (no OCR for scanned documents) and does not understand tables.
- `IndexFlatIP` is exact search; very large corpora would need an approximate FAISS index.

## Next steps

- Measure the LLM extraction mode and the OpenAI-embedding RAG mode on both evaluation sets, and add more held-out advisories.
- Add a reranker (cross-encoder) after hybrid retrieval.
- LLM-as-judge evaluation of answer quality, not only retrieval.
- Multi-turn memory, and scaling the vector store (an approximate FAISS index, or pgvector for a shared database).

## License

MIT
