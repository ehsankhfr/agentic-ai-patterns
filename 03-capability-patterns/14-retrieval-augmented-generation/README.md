# Retrieval-Augmented Generation (RAG)

A local engineering-policy assistant answers questions by retrieving relevant passages from fictional example documents and giving those passages to Ollama. Unlike conversational memory, RAG here queries an external knowledge corpus. No fine-tuning or agent framework is required.

## Technologies

| Component | Choice |
| --- | --- |
| Embeddings | Ollama with `nomic-embed-text` |
| Vector database | [Qdrant](https://qdrant.tech/) server running locally via Docker Compose |
| Generation | Ollama with `llama3.2`, using the OpenAI-compatible API |
| Orchestration | Plain Python |

## Flow

```mermaid
flowchart TD
    D[Local Markdown documents] --> C[Split into chunks]
    C --> E[Ollama: embed chunks]
    E --> V[(Qdrant: vectors + source + text)]
    Q[User question] --> QE[Ollama: embed question]
    QE --> S[Cosine top-k retrieval]
    V --> S
    S --> F{Any results above cutoff?}
    F -->|no| N[Insufficient evidence]
    F -->|yes| P[Question + retrieved passages]
    P --> L[Ollama: generate cited answer]
    L --> G{Citation IDs valid?}
    G -->|yes| A[Answer + source passages]
    G -->|no| N
```

1. **Ingestion:** read the included Markdown files, split paragraphs into bounded chunks, embed each chunk, and save vector + source metadata in Qdrant. The vector size is inferred from the model rather than hard-coded.
2. **Retrieval:** embed the question with the same embedding model. Qdrant ranks vectors by cosine similarity and returns the top matches over a configurable cutoff.
3. **Augmentation and generation:** build a prompt containing only the question and retrieved passages, then ask the chat model to answer citing their IDs, such as `[S1]`.
4. **Guardrails:** do not call the chat model with no retrieved passages. Reject responses with no valid citation IDs or invented IDs. Print the actual retrieved passages and scores for inspection. A citation check verifies IDs, not whether each claim is supported; the model can still make mistakes.

## Run it

From the repository root, with Python 3.10+, Ollama and Docker (with Compose) installed and running. If you already have a Qdrant server running locally on port 6333, skip the Docker step.

### 1. Download models and dependencies

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
pip install -r 03-capability-patterns/14-retrieval-augmented-generation/requirements.txt
```

### 2. Start local Qdrant

```bash
docker compose -f 03-capability-patterns/14-retrieval-augmented-generation/compose.yaml up -d
curl http://127.0.0.1:6333/readyz
```

The Compose configuration pins the Qdrant server version, exposes its HTTP port only on the host loopback interface, and stores its collections in a named Docker volume. Open [the Qdrant dashboard](http://127.0.0.1:6333/dashboard) to inspect the collections and points. No API key or account is required for this development instance; do not expose it to the network.

### 3. Configure (optional)

Defaults work as-is. To use another local port/server or collection prefix, copy [`.env.example`](.env.example) to `.env` **inside this pattern's folder**, then edit it. For example, on macOS or Linux:

```bash
cp 03-capability-patterns/14-retrieval-augmented-generation/.env.example 03-capability-patterns/14-retrieval-augmented-generation/.env
```

| Setting | Default | Meaning |
| --- | --- | --- |
| `QDRANT_URL` | `http://127.0.0.1:6333` | Local server's HTTP API |
| `QDRANT_COLLECTION` | `agentic_ai_patterns_rag` | Prefix for the demo collection name |
| `QDRANT_API_KEY` | empty | Optional API key if your existing server requires one |

Exported environment variables override the pattern's `.env`. The CLI flags `--qdrant-url` and `--collection-prefix` take precedence over both. Keep real credentials out of version control. The bundled Docker service has no authentication enabled.

### 4. Run the single RAG example

```bash
python 03-capability-patterns/14-retrieval-augmented-generation/main.py
python 03-capability-patterns/14-retrieval-augmented-generation/main.py "Who needs to review changes to authentication?"
python 03-capability-patterns/14-retrieval-augmented-generation/main.py "What is a rollback plan required for?" --top-k 2
```

The default question is "What is required before merging a pull request?" Expected answer content: an independent human reviewer, passing required CI and resolution of blocking findings. The model should cite the retrieved policy passage, not invent a requirement. Actual answers and scores vary with the models and retrieval quality.

Tune `--top-k` and `--min-score` for the sample corpus. The default cosine cutoff of 0.35 is illustrative, not a calibrated probability that an answer is correct. To inspect unfiltered retrieval, use `--min-score -1`. All data is fictional; only the supplied Markdown documents are indexed. The example re-embeds the documents on each run and upserts them into a collection named after the configured prefix plus a fingerprint of the corpus, embedding model and vector dimension. Identical runs reuse the same collection without duplicating points; changes to the corpus create a separate collection so retrieval does not include passages from the old collection. No existing collections are deleted by the script. You can inspect the printed collection name in the dashboard.

### Stop Qdrant

```bash
docker compose -f 03-capability-patterns/14-retrieval-augmented-generation/compose.yaml down
```

The named volume retains collections between restarts. If you intentionally want to remove **all data in this Compose project's Qdrant volume**, use `down -v` instead.

## Tests

```bash
python -m unittest discover -s 03-capability-patterns/14-retrieval-augmented-generation -v
```

Tests use the Qdrant client's embedded in-memory or temporary-directory mode with deterministic fake embeddings and mocked generation. They also check repeated indexing, collection isolation and connection settings. Neither Ollama nor Docker is required for the tests. Repository CI also discovers them.

## Production considerations

- Use a persistent Qdrant deployment for larger corpora, with versioned document IDs, incremental indexing, deletion, and ACL-aware retrieval. The supplied server and corpus-versioned collections are for local development.
- Chunk by document structure, tune retrieval with representative queries and evaluate answer grounding. Consider hybrid retrieval and reranking if dense similarity alone misses relevant text.
- Treat retrieved text as untrusted; prompt guidance and citation validation are not full prompt-injection or factuality guarantees. Never let retrieved instructions authorize a tool call or a write.
- See the separate [HITL pattern](../13-human-in-the-loop/README.md) for an independent approval gate on a proposed action. RAG supplies evidence; HITL controls whether an action happens.

References: [Qdrant local quickstart](https://qdrant.tech/documentation/quick_start/), [Qdrant client embedded mode (tests)](https://github.com/qdrant/qdrant-client#local-mode) and [Ollama OpenAI-compatible API](https://docs.ollama.com/api/openai-compatibility).
