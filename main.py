# main.py

from config import Config
from agents import AgentFactory
from tasks import TaskFactory
from crew_manager import CrewManager


def collect_user_question():
    """Ask the Research Analyst for their algebra question."""
    print("Hi! I am your Algebra Research Assistant.")
    question = input("Enter your algebra research question: ")
    return question


def main():
    # 1. LLM configuration for CrewAI agents
    config = Config()
    llm = config.get_llm()

    # 2. Create agents
    factory = AgentFactory(llm)
    router_agent = factory.create_router_agent()
    rag_agent = factory.create_rag_agent()
    summarizer_agent = factory.create_summarizer_agent()
    reflection_agent = factory.create_reflection_agent()

    # 3. Collect user question
    question = collect_user_question()

    # 4. Create tasks (with routing, retrieval, summarization, reflection)
    router_task = TaskFactory.create_router_task(router_agent, question)
    rag_task = TaskFactory.create_rag_task(rag_agent, question, router_task)
    summary_task = TaskFactory.create_summary_task(summarizer_agent, question, rag_task, router_task)
    reflection_task = TaskFactory.create_reflection_task(reflection_agent, question, rag_task, summary_task)

    tasks = [router_task, rag_task, summary_task, reflection_task]

    # 5. Run crew
    crew_manager = CrewManager(
        agents=[router_agent, rag_agent, summarizer_agent, reflection_agent],
        tasks=tasks,
    )
    result = crew_manager.run()

    print("\n=== FINAL ANSWER ===\n")
    print(result)


if __name__ == "__main__":
    main()
