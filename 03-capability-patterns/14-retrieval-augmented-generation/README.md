# Retrieval-Augmented Generation (RAG)

A local engineering-policy assistant answers questions by retrieving relevant passages from fictional example documents and giving those passages to Ollama. Unlike conversational memory, RAG here queries an external knowledge corpus. No fine-tuning or agent framework is required.

## Technologies

| Component | Choice |
| --- | --- |
| Embeddings | Ollama with `nomic-embed-text` |
| Vector database | [Qdrant](https://qdrant.tech/) Python client in local, in-memory mode |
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

From the repo root, with Python 3.10+ and Ollama running:

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
pip install -r 03-capability-patterns/14-retrieval-augmented-generation/requirements.txt

python 03-capability-patterns/14-retrieval-augmented-generation/main.py
python 03-capability-patterns/14-retrieval-augmented-generation/main.py "Who needs to review changes to authentication?"
python 03-capability-patterns/14-retrieval-augmented-generation/main.py "What is a rollback plan required for?" --top-k 2
```

The default question is "What is required before merging a pull request?" Expected answer content: an independent human reviewer, passing required CI and resolution of blocking findings. The model should cite the retrieved policy passage, not invent a requirement. Actual answers and scores vary with the models and retrieval quality.

Tune `--top-k` and `--min-score` for the sample corpus. The default cosine cutoff of 0.35 is illustrative, not a calibrated probability that an answer is correct. To inspect unfiltered retrieval, use `--min-score -1`. All data is fictional; only the supplied Markdown documents are indexed. Qdrant is recreated on every run and no Docker container is required.

## Tests

```bash
python -m unittest discover -s 03-capability-patterns/14-retrieval-augmented-generation -v
```

Tests exercise real local vector search with deterministic fake embeddings and a mocked chat model, so no Ollama server is needed. Repository CI also discovers them.

## Production considerations

- Use a persistent Qdrant deployment for larger corpora, with versioned document IDs, incremental indexing, deletion, and ACL-aware retrieval. An in-memory collection is only a teaching demo.
- Chunk by document structure, tune retrieval with representative queries and evaluate answer grounding. Consider hybrid retrieval and reranking if dense similarity alone misses relevant text.
- Treat retrieved text as untrusted; prompt guidance and citation validation are not full prompt-injection or factuality guarantees. Never let retrieved instructions authorize a tool call or a write.
- See the separate [HITL pattern](../13-human-in-the-loop/README.md) for an independent approval gate on a proposed action. RAG supplies evidence; HITL controls whether an action happens.

References: [Qdrant client local mode](https://github.com/qdrant/qdrant-client#local-mode) and [Ollama OpenAI-compatible API](https://docs.ollama.com/api/openai-compatibility).
