"""LangChain RAG chain with Preval tracing.

Usage:
    pip install preval[langchain] langchain-openai
    export OPENAI_API_KEY="sk-..."
    export PREVAL_API_KEY="pk_..."
    python langchain_rag.py
"""

from _common import init_preval

p = init_preval("langchain-example")
handler = p.langchain_handler()

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert in {topic}. Answer concisely."),
    ("user", "{question}"),
])
llm = ChatOpenAI(model="gpt-4.1-mini")
chain = prompt | llm | StrOutputParser()

result = chain.invoke(
    {"topic": "AI observability", "question": "Why do LLM apps need tracing?"},
    config={"callbacks": [handler]},
)

print(result)
print("\n✓ Trace sent to Preval — see the full chain waterfall in your dashboard")
