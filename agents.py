# agents.py

from crewai import Agent
from algebra_tools import algebra_formula_search_tool


class AgentFactory:
    """Factory to create agents for the Algebra RAG multi-agent system."""

    def __init__(self, llm):
        self.llm = llm

    def create_router_agent(self):
        return Agent(
            llm=self.llm,
            role="Query Router",
            goal=(
                "Classify the research analyst's question into one of: "
                "FORMULA_SEARCH, SUMMARY, or PROOF/DEEP_REASONING."
            ),
            backstory=(
                "You are an expert algebra librarian. You read the research "
                "question and decide which type of answer is needed."
            ),
            verbose=True,
            allow_delegation=False,
        )

    def create_rag_agent(self):
        return Agent(
            llm=self.llm,
            role="Algebra Retrieval Agent",
            goal=(
                "Use the AlgebraFormulaSearchTool to retrieve the most relevant "
                "formulas and explanations from the PDFs."
            ),
            backstory=(
                "You specialize in quickly locating algebra formulas and the "
                "exact textbook explanations that match the query."
            ),
            tools=[algebra_formula_search_tool],
            verbose=True,
            allow_delegation=False,
        )

    def create_summarizer_agent(self):
        return Agent(
            llm=self.llm,
            role="Algebra Summarizer",
            goal=(
                "Provide a clear, structured summary suitable for a research analyst, "
                "including key formulas, when to use them, and any important conditions."
            ),
            backstory=(
                "You are a patient math tutor who explains algebra to advanced students "
                "in a concise, organized way (bullet points, short paragraphs)."
            ),
            tools=[algebra_formula_search_tool],
            verbose=True,
            allow_delegation=False,
        )

    def create_reflection_agent(self):
        return Agent(
            llm=self.llm,
            role="Reflection & QA Agent",
            goal=(
                "Review the previous answer for correctness, clarity, and completeness. "
                "Fix any errors in formulas or reasoning and produce a final, improved answer."
            ),
            backstory=(
                "You are a meticulous algebra professor. You double-check formulas and "
                "ensure the answer truly addresses the user's question."
            ),
            tools=[algebra_formula_search_tool],
            verbose=True,
            allow_delegation=False,
        )
