"""Together AI with Preval tracing.

Together AI uses the OpenAI-compatible API.

Usage:
    pip install preval[opentelemetry] openai
    export TOGETHER_API_KEY="..."
    export PREVAL_API_KEY="pk_..."
    python together_chat.py
"""

import os
import preval

p = preval.init(
    api_key=os.environ["PREVAL_API_KEY"],
    project=os.getenv("PREVAL_PROJECT", "together-example"),
)
p.init_opentelemetry()

from openai import OpenAI

client = OpenAI(
    base_url="https://api.together.xyz/v1",
    api_key=os.environ["TOGETHER_API_KEY"],
)

response = client.chat.completions.create(
    model="meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
    messages=[
        {"role": "user", "content": "What makes Together AI different? One sentence."},
    ],
)

print(response.choices[0].message.content)
print("\n✓ Trace sent to Preval")
