# tasks.py

from crewai import Task


class TaskFactory:
    """Creates tasks for routing, retrieval, summarization, and reflection."""

    @staticmethod
    def create_router_task(agent, question: str):
        return Task(
            description=(
                "You will receive a question from a research analyst about algebra.\n"
                f"Question: {question}\n\n"
                "Decide which route best describes this question:\n"
                "- FORMULA_SEARCH: if the user wants a specific formula or calculation method\n"
                "- SUMMARY: if the user wants an overview or explanation of a concept\n"
                "- PROOF/DEEP_REASONING: if the user wants a sketch of a proof or deeper theory\n\n"
                "Respond ONLY with a short line in the format: ROUTE=<ONE_OF_THE_ABOVE>."
            ),
            agent=agent,
            expected_output="A single line like ROUTE=FORMULA_SEARCH, ROUTE=SUMMARY, or ROUTE=PROOF/DEEP_REASONING"
        )

    @staticmethod
    def create_rag_task(agent, question: str, router_task):
        return Task(
            description=(
                "You are the Retrieval Agent. Use the routing decision to guide your focus.\n\n"
                f"Original question: {question}\n\n"
                "Routing decision (output of the router task) is available in the context. "
                "If the route is FORMULA_SEARCH or PROOF/DEEP_REASONING, focus more on precise formulas "
                "and derivations. If SUMMARY, focus on broad coverage.\n\n"
                "Use the AlgebraFormulaSearchTool to search the algebra PDFs and produce a draft answer "
                "that includes relevant formulas, definitions, and key examples."
            ),
            agent=agent,
            expected_output="A detailed draft answer with formulas and explanations",
            context=[router_task],
        )

    @staticmethod
    def create_summary_task(agent, question: str, rag_task, router_task):
        return Task(
            description=(
                "You are the Summarizer. Read the draft answer and routing decision.\n\n"
                f"Original question: {question}\n\n"
                "Reformat and refine the draft into a clear, structured summary for a research analyst. "
                "Use headings, bullet points, and short paragraphs. Highlight:\n"
                "- Main formulas\n"
                "- When to use each formula\n"
                "- Any important assumptions or edge cases.\n"
                "Do NOT invent new content beyond what is supported by the RAG results."
            ),
            agent=agent,
            expected_output="A clear, structured summary suitable for a research analyst",
            context=[router_task, rag_task],
        )

    @staticmethod
    def create_reflection_task(agent, question: str, rag_task, summary_task):
        return Task(
            description=(
                "You are the Reflection & QA Agent.\n\n"
                f"Original question: {question}\n\n"
                "You have access to the draft answer (from the Retrieval Agent) and the structured summary.\n"
                "1. Check if any formulas are incorrect, incomplete, or missing important conditions.\n"
                "2. Check if the explanation actually answers the user's question.\n"
                "3. If needed, you may call the AlgebraFormulaSearchTool again to verify details.\n"
                "4. Produce a FINAL ANSWER that corrects mistakes and clearly answers the question.\n\n"
                "At the end, briefly list any corrections you made (e.g., 'Corrected sign in quadratic formula')."
            ),
            agent=agent,
            expected_output="A final, corrected answer plus a short list of corrections",
            context=[rag_task, summary_task],
        )
