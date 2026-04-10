"""LlamaIndex RAG with Preval tracing.

LlamaIndex is auto-instrumented via OpenTelemetry / OpenLLMetry.

Usage:
    pip install preval[opentelemetry] llama-index llama-index-llms-openai
    export OPENAI_API_KEY="sk-..."
    export PREVAL_API_KEY="pk_..."
    python llamaindex_rag.py
"""

import os
import preval

p = preval.init(
    api_key=os.environ["PREVAL_API_KEY"],
    project=os.getenv("PREVAL_PROJECT", "llamaindex-example"),
)
p.init_opentelemetry()

from llama_index.core import VectorStoreIndex, Document

# Create a simple in-memory index from text documents
documents = [
    Document(text="Preval is an AI agent observability platform. It traces LLM calls, evaluates quality, and helps you debug production agents."),
    Document(text="Preval supports OpenAI, Anthropic, Groq, LangChain, CrewAI, LiveKit, and 20+ other frameworks."),
    Document(text="The Preval SDK is available on PyPI: pip install preval. It takes 3 lines to instrument your app."),
]

index = VectorStoreIndex.from_documents(documents)
query_engine = index.as_query_engine()

# This query triggers: embedding → retrieval → LLM generation — all traced
response = query_engine.query("What frameworks does Preval support?")

print(response)
print("\n✓ Full RAG pipeline traced to Preval (embedding + retrieval + generation)")
