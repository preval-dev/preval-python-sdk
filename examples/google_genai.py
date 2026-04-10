"""Google Generative AI (Gemini) with Preval tracing.

Usage:
    pip install preval[opentelemetry] google-generativeai
    export GOOGLE_API_KEY="..."
    export PREVAL_API_KEY="pk_..."
    python google_genai.py
"""

import os
import preval

p = preval.init(
    api_key=os.environ["PREVAL_API_KEY"],
    project=os.getenv("PREVAL_PROJECT", "google-genai-example"),
)
p.init_opentelemetry()

import google.generativeai as genai

genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

model = genai.GenerativeModel("gemini-1.5-flash")
response = model.generate_content("What is Gemini? One sentence.")

print(response.text)
print("\n✓ Trace sent to Preval")
