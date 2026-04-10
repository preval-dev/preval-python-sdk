"""AWS Bedrock with Preval tracing.

Usage:
    pip install preval[opentelemetry] boto3
    # aws configure
    export PREVAL_API_KEY="pk_..."
    python bedrock_chat.py
"""

import json
from _common import init_preval

p = init_preval("bedrock-example")
p.init_opentelemetry()

import boto3

client = boto3.client("bedrock-runtime", region_name="us-east-1")

response = client.invoke_model(
    modelId="anthropic.claude-3-haiku-20240307-v1:0",
    contentType="application/json",
    body=json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 256,
        "messages": [{"role": "user", "content": "What is AWS Bedrock? One sentence."}],
    }),
)

result = json.loads(response["body"].read())
print(result["content"][0]["text"])
print("\n✓ Trace sent to Preval")
