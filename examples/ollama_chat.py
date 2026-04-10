"""Ollama (local LLM) with Preval tracing.

Ollama uses the OpenAI-compatible API, so Preval auto-traces it.

Usage:
    pip install preval[opentelemetry] openai
    # Make sure Ollama is running: ollama serve
    export PREVAL_API_KEY="pk_..."
    python ollama_chat.py
"""

import os
import preval

p = preval.init(
    api_key=os.environ["PREVAL_API_KEY"],
    project=os.getenv("PREVAL_PROJECT", "ollama-example"),
)
p.init_opentelemetry()

from openai import OpenAI

# Ollama exposes an OpenAI-compatible API on localhost
client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",  # required but unused
)

response = client.chat.completions.create(
    model="llama3.2",
    messages=[
        {"role": "user", "content": "What is observability? One sentence."},
    ],
)

print(response.choices[0].message.content)
print("\n✓ Trace sent to Preval")
