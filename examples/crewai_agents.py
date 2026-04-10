"""CrewAI multi-agent crew with Preval tracing.

Usage:
    pip install preval[opentelemetry] crewai crewai-tools
    export OPENAI_API_KEY="sk-..."
    export PREVAL_API_KEY="pk_..."
    python crewai_agents.py
"""

from _common import init_preval

p = init_preval("crewai-example")
p.init_opentelemetry()

from crewai import Agent, Task, Crew

researcher = Agent(
    role="AI Researcher",
    goal="Find the latest trends in AI agent observability",
    backstory="You are a senior AI researcher focused on LLM monitoring tools.",
    verbose=True,
)

writer = Agent(
    role="Technical Writer",
    goal="Write a concise summary of the research findings",
    backstory="You turn complex technical research into clear, actionable summaries.",
    verbose=True,
)

research_task = Task(
    description="Research the top 3 trends in AI agent observability for 2026.",
    expected_output="A bullet-point list of 3 trends with one sentence each.",
    agent=researcher,
)

write_task = Task(
    description="Write a 100-word summary of the research findings.",
    expected_output="A concise paragraph summarizing the key trends.",
    agent=writer,
)

crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, write_task],
    verbose=True,
)

result = crew.kickoff()
print("\n--- Result ---")
print(result)
print("\n✓ Full crew trace sent to Preval")
