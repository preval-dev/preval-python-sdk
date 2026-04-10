"""AutoGen multi-agent conversation with Preval tracing.

AutoGen agents use OpenAI under the hood — Preval auto-traces all LLM calls.

Usage:
    pip install preval[opentelemetry] pyautogen
    export OPENAI_API_KEY="sk-..."
    export PREVAL_API_KEY="pk_..."
    python autogen_chat.py
"""

import os
import preval

p = preval.init(
    api_key=os.environ["PREVAL_API_KEY"],
    project=os.getenv("PREVAL_PROJECT", "autogen-example"),
)
p.init_opentelemetry()

import autogen

config_list = [{"model": "gpt-4.1-mini", "api_key": os.environ["OPENAI_API_KEY"]}]

assistant = autogen.AssistantAgent(
    name="assistant",
    llm_config={"config_list": config_list},
)

user_proxy = autogen.UserProxyAgent(
    name="user",
    human_input_mode="NEVER",
    max_consecutive_auto_reply=2,
    code_execution_config=False,
)

# All LLM calls in this conversation are auto-traced
user_proxy.initiate_chat(
    assistant,
    message="Explain the difference between tracing and logging in 3 bullets.",
)

print("\n✓ All agent conversations traced to Preval")
