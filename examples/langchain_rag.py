"""LangChain RAG chain with Preval tracing.

Traces every chain step: prompt template, LLM call, retriever, tool use.

Usage:
    pip install preval[langchain] langchain-openai
    export OPENAI_API_KEY="sk-..."
    export PREVAL_API_KEY="pk_..."
    python langchain_rag.py
"""

import os
import preval

p = preval.init(
    api_key=os.environ["PREVAL_API_KEY"],
    project=os.getenv("PREVAL_PROJECT", "langchain-example"),
)

# Get the Preval callback handler — it auto-captures chains, LLM calls, tools
handler = p.langchain_handler()

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Build a simple chain
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert in {topic}. Answer concisely."),
    ("user", "{question}"),
])
llm = ChatOpenAI(model="gpt-4.1-mini")
chain = prompt | llm | StrOutputParser()

# Run with the Preval callback — every step is traced
result = chain.invoke(
    {"topic": "AI observability", "question": "Why do LLM apps need tracing?"},
    config={"callbacks": [handler]},
)

print(result)
print("\n✓ Trace sent to Preval — see the full chain waterfall in your dashboard")
