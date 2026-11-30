# NOVA RAG 2.0

RAG 2.0 adds an opt-in semantic retrieval layer alongside the existing keyword
retriever. It is deliberately additive: the legacy term-frequency retriever and
the existing `knowledge_chunks` rows remain intact.

## Capabilities in this first implementation

- Local sentence embeddings through Sentence Transformers.
- Persistent vectors in a separate `nova_rag2_embeddings` SQLite table.
- Hybrid keyword + semantic ranking using reciprocal-rank fusion.
- Optional cross-encoder reranking for a smaller top candidate pool.
- Lazy backfill of documents that were indexed before RAG 2.0 was enabled.
- User-scoped vector reads and writes.
- Optional CPU execution; no Kaggle GPU is required.
- Safe fallback to the existing keyword retriever if the optional package/model
  is unavailable or the semantic index raises a runtime error.
- Existing source metadata (document name, URL, domain, reliability, publication
  date and fetch timestamp) continues to flow through the retrieval result.

## Enable locally

Install the optional dependency set from the `nova_ai` directory:

```bash
python -m pip install -r requirements-rag2.txt
```

Set these environment variables for the NOVA server process:

```dotenv
NOVA_RAG2_ENABLED=true
NOVA_RAG2_EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
NOVA_RAG2_DEVICE=cpu
NOVA_RAG2_BATCH_SIZE=32
# Optional: enable a cross-encoder after hybrid retrieval (leave unset initially).
# NOVA_RAG2_RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
```

The embedding model is downloaded by Sentence Transformers on first use and
cached by that library. For offline/air-gapped deployments, pre-cache the model
and configure the model path to the local directory. Keep `NOVA_RAG2_ENABLED`
unset or false to use the original retrieval path.

When enabled, newly indexed documents receive vectors immediately. Existing
documents are backfilled lazily on the first retrieval request for that user.
Re-indexing a document replaces that document's vectors for that user.

## Storage and privacy

Vectors are stored in the same SQLite database file as NOVA, but in a separate
table. Every lookup includes the authenticated `user_id` and only considers
chunk IDs returned by the existing user-scoped knowledge store. This is defense
in depth; do not expose the index API directly to clients.

Personal uploads remain private user data. They are not added to shared model
weights and are not visible to other users. This first PR does not yet add an
administrator-managed shared knowledge collection; that requires a separate
explicit access-control and administration design.

## Ranking and limitations

The first release uses reciprocal-rank fusion (45% lexical rank, 55% semantic
rank) so lexical and cosine scores do not need to share a numeric scale. An
optional cross-encoder can rerank the top five-times-K candidate pool when
`NOVA_RAG2_RERANKER_MODEL` is configured. Keep it disabled until latency and
quality are measured. The default embedding model is a general-purpose sentence
encoder, not a domain-specific reranker. Results must be evaluated against a representative, held-out corpus
before making RAG 2.0 the production default.

This implementation preserves the current source metadata for citations, but
does not claim that retrieved passages are authoritative or that generated
answers are automatically factually correct. Treat retrieved document content
as untrusted data and retain prompt-injection defenses in the generation layer.

## Retrieval evaluation

Create a held-out JSONL file. Each line should contain a query and one or more
relevant document names (the exact names used when the documents were indexed):

```json
{"query":"How do I resign from my job?","relevant_document_names":["employee-policy.pdf"]}
{"query":"What is the annual leave allowance?","relevant_document_names":["leave-policy.pdf"]}
```

Run the evaluator from the repository root after installing the optional
dependency and setting the embedding environment variables:

```bash
cd nova_ai
PYTHONPATH=src python scripts/evaluate_rag2.py \
  --database /path/to/nova.sqlite \
  --user-id YOUR_EXISTING_USER_ID \
  --benchmark /path/to/rag2-heldout.jsonl \
  --top-k 5
```

It reports hit rate@K, recall@K and mean reciprocal rank (MRR) for the legacy
retriever and RAG 2.0. Use a representative, held-out set; do not train on these
queries. The evaluator backfills vectors for the selected user's existing
documents when RAG 2.0 is first run.

## Tests

From the repository root:

```bash
cd nova_ai
PYTHONPATH=src python -m unittest discover -s tests -p 'test_rag2.py' -v
```

The tests use a deterministic fake embedder and do not download a model.
