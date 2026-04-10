"""Anthropic Claude chat with Preval tracing.

Usage:
    pip install preval[opentelemetry] anthropic
    export ANTHROPIC_API_KEY="sk-ant-..."
    export PREVAL_API_KEY="pk_..."
    python anthropic_chat.py
"""

import os
import preval

p = preval.init(
    api_key=os.environ["PREVAL_API_KEY"],
    project=os.getenv("PREVAL_PROJECT", "anthropic-example"),
)
p.init_opentelemetry()

from anthropic import Anthropic

client = Anthropic()

message = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=256,
    messages=[
        {"role": "user", "content": "What makes a good AI observability tool? Be concise."},
    ],
)

print(message.content[0].text)
print("\n✓ Trace sent to Preval")
