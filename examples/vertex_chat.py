"""Google Vertex AI with Preval tracing.

Usage:
    pip install preval[opentelemetry] google-cloud-aiplatform
    # gcloud auth application-default login
    export PREVAL_API_KEY="pk_..."
    python vertex_chat.py
"""

import os
from _common import init_preval

p = init_preval("vertex-example")
p.init_opentelemetry()

import vertexai
from vertexai.generative_models import GenerativeModel

vertexai.init(project=os.getenv("GCP_PROJECT_ID"), location="us-central1")

model = GenerativeModel("gemini-1.5-flash")
response = model.generate_content("What is Vertex AI? One sentence.")

print(response.text)
print("\n✓ Trace sent to Preval")
