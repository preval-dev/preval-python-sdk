"""Groq (fast inference) with Preval tracing.

Usage:
    pip install preval[opentelemetry] groq
    export GROQ_API_KEY="gsk_..."
    export PREVAL_API_KEY="pk_..."
    python groq_chat.py
"""

import os
import preval

p = preval.init(
    api_key=os.environ["PREVAL_API_KEY"],
    project=os.getenv("PREVAL_PROJECT", "groq-example"),
)
p.init_opentelemetry()

from groq import Groq

client = Groq()

response = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[
        {"role": "user", "content": "Write a haiku about monitoring AI agents."},
    ],
)

print(response.choices[0].message.content)
print("\n✓ Trace sent to Preval")
