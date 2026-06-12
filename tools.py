import json
import re
from langchain_core.tools import tool
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from config import VECTOR_STORE_DIR, EMBEDDING_MODEL, LLM_MODEL, RETRIEVAL_TOP_K


def _get_retriever():
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    store = FAISS.load_local(
        str(VECTOR_STORE_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    return store.as_retriever(search_kwargs={"k": RETRIEVAL_TOP_K})


@tool
def search_documents(query: str) -> str:
    """Search company internal documents and return relevant context for a given query."""
    if not VECTOR_STORE_DIR.exists():
        return "No documents have been indexed yet. Please run ingest.py first."
    retriever = _get_retriever()
    docs = retriever.invoke(query)
    if not docs:
        return "No relevant information found in the company documents."
    parts = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "unknown")
        parts.append(f"[Source {i}: {source}]\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


@tool
def calculate_revenue(description: str) -> str:
    """
    Calculate revenue figures from company documents without requiring manual number input.
    Provide a plain-language description of what to calculate,
    e.g. 'total Q3 revenue across all regions' or 'year-over-year growth for product line A'.
    """
    if not VECTOR_STORE_DIR.exists():
        return "No documents have been indexed yet. Please run ingest.py first."

    # Step 1: retrieve relevant financial passages
    retriever = _get_retriever()
    docs = retriever.invoke(description)
    if not docs:
        return "No relevant financial data found in the company documents."
    context = "\n\n".join(doc.page_content for doc in docs)

    # Step 2: extract structured figures from the passages
    llm = ChatAnthropic(model=LLM_MODEL)
    extraction_prompt = f"""From the following company document excerpts, extract all numerical financial figures relevant to: "{description}"

Return ONLY a JSON array like this (no other text):
[
  {{"label": "Q3 North America Revenue", "value": 1500000, "unit": "USD"}},
  {{"label": "Q3 Europe Revenue", "value": 820000, "unit": "USD"}}
]

If no relevant figures are found, return an empty array: []

Document excerpts:
{context}"""

    response = llm.invoke([HumanMessage(content=extraction_prompt)])
    raw = response.content.strip()

    # strip markdown code fences if present
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    try:
        figures = json.loads(raw)
    except json.JSONDecodeError:
        return f"Could not parse financial figures from documents. Raw extraction:\n{raw}"

    if not figures:
        return "No specific financial figures found in the documents for that query."

    # Step 3: compute results in Python
    values = [f["value"] for f in figures if isinstance(f.get("value"), (int, float))]
    total = sum(values)
    unit = figures[0].get("unit", "") if figures else ""

    lines = [f"Revenue figures extracted from company documents for: {description}\n"]
    for f in figures:
        lines.append(f"  - {f['label']}: {f['value']:,.2f} {f.get('unit', '')}")
    lines.append(f"\nTotal: {total:,.2f} {unit}")

    if len(values) > 1:
        avg = total / len(values)
        lines.append(f"Average: {avg:,.2f} {unit}")

    return "\n".join(lines)
