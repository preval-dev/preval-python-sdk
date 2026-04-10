"""AutoGen multi-agent conversation with Preval tracing.

Usage:
    pip install preval[opentelemetry] pyautogen
    export OPENAI_API_KEY="sk-..."
    export PREVAL_API_KEY="pk_..."
    python autogen_chat.py
"""

import os
from _common import init_preval

p = init_preval("autogen-example")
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

user_proxy.initiate_chat(
    assistant,
    message="Explain the difference between tracing and logging in 3 bullets.",
)

print("\n✓ All agent conversations traced to Preval")
