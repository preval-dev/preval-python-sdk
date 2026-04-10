"""OpenRouter (model aggregator) with Preval tracing.

OpenRouter uses the OpenAI-compatible API.

Usage:
    pip install preval[opentelemetry] openai
    export OPENROUTER_API_KEY="sk-or-..."
    export PREVAL_API_KEY="pk_..."
    python openrouter_chat.py
"""

import os
import preval

p = preval.init(
    api_key=os.environ["PREVAL_API_KEY"],
    project=os.getenv("PREVAL_PROJECT", "openrouter-example"),
)
p.init_opentelemetry()

from openai import OpenAI

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

response = client.chat.completions.create(
    model="anthropic/claude-sonnet-4-20250514",
    messages=[
        {"role": "user", "content": "What is OpenRouter? One sentence."},
    ],
)

print(response.choices[0].message.content)
print("\n✓ Trace sent to Preval")
