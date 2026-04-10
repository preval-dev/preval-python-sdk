"""Haystack RAG pipeline with Preval tracing.

Usage:
    pip install preval[opentelemetry] haystack-ai
    export OPENAI_API_KEY="sk-..."
    export PREVAL_API_KEY="pk_..."
    python haystack_rag.py
"""

from _common import init_preval

p = init_preval("haystack-example")
p.init_opentelemetry()

from haystack import Pipeline
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage

pipeline = Pipeline()
pipeline.add_component("llm", OpenAIChatGenerator(model="gpt-4.1-mini"))

result = pipeline.run({
    "llm": {
        "messages": [ChatMessage.from_user("What is Haystack? Answer in one sentence.")],
    },
})

print(result["llm"]["replies"][0].text)
print("\n✓ Trace sent to Preval")
