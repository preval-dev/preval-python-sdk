"""Haystack RAG pipeline with Preval tracing.

Haystack is auto-instrumented via OpenTelemetry / OpenLLMetry.

Usage:
    pip install preval[opentelemetry] haystack-ai
    export OPENAI_API_KEY="sk-..."
    export PREVAL_API_KEY="pk_..."
    python haystack_rag.py
"""

import os
import preval

p = preval.init(
    api_key=os.environ["PREVAL_API_KEY"],
    project=os.getenv("PREVAL_PROJECT", "haystack-example"),
)
p.init_opentelemetry()

from haystack import Pipeline
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage

pipeline = Pipeline()
pipeline.add_component("llm", OpenAIChatGenerator(model="gpt-4.1-mini"))

# Run the pipeline — the LLM call is auto-traced
result = pipeline.run({
    "llm": {
        "messages": [
            ChatMessage.from_user("What is Haystack? Answer in one sentence."),
        ],
    },
})

print(result["llm"]["replies"][0].text)
print("\n✓ Trace sent to Preval")
