"""LlamaIndex RAG with Preval tracing.

Usage:
    pip install preval[opentelemetry] llama-index llama-index-llms-openai
    export OPENAI_API_KEY="sk-..."
    export PREVAL_API_KEY="pk_..."
    python llamaindex_rag.py
"""

from _common import init_preval

p = init_preval("llamaindex-example")
p.init_opentelemetry()

from llama_index.core import VectorStoreIndex, Document

documents = [
    Document(text="Preval is an AI agent observability platform that traces LLM calls and evaluates quality."),
    Document(text="Preval supports OpenAI, Anthropic, Groq, LangChain, CrewAI, LiveKit, and 20+ other frameworks."),
    Document(text="The Preval SDK is available on PyPI: pip install preval. It takes 3 lines to instrument your app."),
]

index = VectorStoreIndex.from_documents(documents)
query_engine = index.as_query_engine()

response = query_engine.query("What frameworks does Preval support?")

print(response)
print("\n✓ Full RAG pipeline traced to Preval (embedding + retrieval + generation)")
