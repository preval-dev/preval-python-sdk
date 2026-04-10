"""OpenRouter (model aggregator) with Preval tracing.

Usage:
    pip install preval[opentelemetry] openai
    export OPENROUTER_API_KEY="sk-or-..."
    export PREVAL_API_KEY="pk_..."
    python openrouter_chat.py
"""

import os
from _common import init_preval

p = init_preval("openrouter-example")
p.init_opentelemetry()

from openai import OpenAI

client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])

response = client.chat.completions.create(
    model="anthropic/claude-sonnet-4-20250514",
    messages=[{"role": "user", "content": "What is OpenRouter? One sentence."}],
)

print(response.choices[0].message.content)
print("\n✓ Trace sent to Preval")
