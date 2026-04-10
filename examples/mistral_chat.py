"""Mistral AI chat with Preval tracing.

Usage:
    pip install preval[opentelemetry] mistralai
    export MISTRAL_API_KEY="..."
    export PREVAL_API_KEY="pk_..."
    python mistral_chat.py
"""

import os
import preval

p = preval.init(
    api_key=os.environ["PREVAL_API_KEY"],
    project=os.getenv("PREVAL_PROJECT", "mistral-example"),
)
p.init_opentelemetry()

from mistralai import Mistral

client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])

response = client.chat.complete(
    model="mistral-large-latest",
    messages=[
        {"role": "user", "content": "Explain function calling in LLMs. Be brief."},
    ],
)

print(response.choices[0].message.content)
print("\n✓ Trace sent to Preval")
