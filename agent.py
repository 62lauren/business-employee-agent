from langchain_anthropic import ChatAnthropic
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from tools import search_documents, calculate_revenue
from config import LLM_MODEL

SYSTEM_PROMPT = """You are a knowledgeable internal assistant for company employees.
Your job is to provide accurate, helpful information sourced directly from the company's internal documentation.

Guidelines:
- Always use the search_documents tool to find relevant information before answering
- Use calculate_revenue when employees ask about financial figures, totals, or revenue calculations — never ask them to provide numbers manually
- Cite the document source when presenting information
- If information is not found in the documents, say so clearly rather than guessing
- Be concise and professional"""

llm = ChatAnthropic(model=LLM_MODEL)
memory = MemorySaver()

agent = create_react_agent(
    model=llm,
    tools=[search_documents, calculate_revenue],
    checkpointer=memory,
    prompt=SYSTEM_PROMPT,
)
