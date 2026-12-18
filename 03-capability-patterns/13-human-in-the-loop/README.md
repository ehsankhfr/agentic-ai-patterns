# Human-in-the-Loop (HITL)

A code-review agent asks a local Ollama model to draft feedback on an illustrative pull-request diff. LangGraph checkpoints the draft and pauses with `interrupt()` so a human can review it. The orchestrator resumes the same thread with `Command(resume=...)` after the human explicitly approves or rejects the exact saved draft.

This is the single HITL example in [main.py](main.py). The model drafts a proposed comment but has no publishing capability. Only the graph can record the approved comment, and it does not regenerate it after approval.

## Flow

```mermaid
flowchart TD
    A([Sample PR diff]) --> D[Ollama drafts review comment]
    D --> P[LangGraph saves state]
    P --> H{Interrupt: human reviews exact draft}
    H -->|approve| S([Simulated publish])
    H -->|reject or invalid| R([Stop: no comment])
    classDef human fill:#fde8c8,stroke:#d9822b,color:#000
    class H human
```

1. Draft a review comment with Ollama using the supplied diff as data.
2. Save the proposed comment in the graph state and expose it to the reviewer via a LangGraph interrupt.
3. Resume the same checkpoint with the human's decision. Only `approve` permits publication; any other response stops the graph.
4. Record the exact approved comment as a simulated publish. No real GitHub API call, approval, or merge is performed.

## Run it

Start Ollama and pull the default chat model as described in the [setup instructions](../../README.md#setup). From the repository root:

```bash
ollama pull llama3.2
pip install -r 03-capability-patterns/13-human-in-the-loop/requirements.txt

# Interactive: inspect the draft and type approve or reject.
python 03-capability-patterns/13-human-in-the-loop/main.py

# Scripted teaching walkthrough: one approval and one rejection.
python 03-capability-patterns/13-human-in-the-loop/main.py --demo
```

The included sample diff changes the percent calculation in a discount function. The model should identify that the changed code no longer divides the percentage by 100. Actual draft wording varies.

This example uses the open-source [LangGraph interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts) API with an in-memory checkpointer. It demonstrates framework-managed pause/resume in one process without a separate database. Checkpoints do not survive a process restart.

## Tests

```bash
python -m unittest discover -s 03-capability-patterns/13-human-in-the-loop -v
```

Tests exercise actual LangGraph interrupts and resumption with a mocked LLM. They check exact draft publication, rejection, invalid decisions, model failures and the CLI entry point without requiring Ollama.

## Production considerations

- Authenticate reviewers and bind approval to an immutable action payload and the exact PR revision, along with reviewer identity, expiry and a unique request ID. Default to rejection when uncertain.
- Use a durable checkpointer, an appropriate audit log, and idempotent writeback with reconciliation for ambiguous external delivery outcomes.
- Keep model generation outside interrupt nodes because the node restarts on resume. Never expose the real publishing or merge function to the model.
- A simulated publish is not a real PR review or approval. Scripted decisions are only for demonstrations.
- See the separate [RAG pattern](../14-retrieval-augmented-generation/README.md) for retrieving supporting evidence before generation.
