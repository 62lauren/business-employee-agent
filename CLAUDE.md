# Business Employee Agent

An internal knowledge assistant for employees. Answers questions from company documentation via RAG and computes revenue figures directly from source documents — no manual number entry needed.

## Stack

- **Agent framework**: LangGraph (`create_react_agent` + `MemorySaver`)
- **LLM**: Claude `claude-sonnet-4-6` via `langchain-anthropic`
- **Embeddings**: OpenAI `text-embedding-3-small`
- **Vector store**: Chroma (local, persisted to `vector_store/`)
- **Document loaders**: LangChain community loaders (PDF, DOCX, TXT)

## Project Structure

```
business-employee-agent/
├── CLAUDE.md
├── .env                    ← ANTHROPIC_API_KEY, OPENAI_API_KEY (not committed)
├── requirements.txt
├── config.py               ← env loading and constants
├── ingest.py               ← one-time document indexing pipeline
├── tools.py                ← search_documents + calculate_revenue tools
├── agent.py                ← LangGraph ReAct agent with memory
├── main.py                 ← CLI chat loop
├── documents/              ← drop company docs here (PDF, DOCX, TXT)
└── vector_store/           ← auto-created by ingest.py
```

## Setup

```bash
pip install -r requirements.txt
# Add ANTHROPIC_API_KEY and OPENAI_API_KEY to .env
# Drop company documents into documents/
python ingest.py        # index documents (re-run to refresh)
python main.py          # start the agent
```

## Tools

- **`search_documents`** — semantic search over indexed company docs, returns top-5 relevant chunks
- **`calculate_revenue`** — retrieves financial passages from docs, extracts figures via LLM, performs arithmetic in Python (no employee input needed)

## Memory

Conversation history is persisted per session via LangGraph `MemorySaver`. Each `main.py` run gets a unique `thread_id`, enabling natural follow-up questions within a session.

## Adding Documents

Drop any `.pdf`, `.docx`, or `.txt` files into `documents/` and re-run `python ingest.py`. The vector store will be rebuilt.
