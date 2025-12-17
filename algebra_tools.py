# algebra_tools.py

from crewai.tools import tool
from algebra_rag import AlgebraRAG

# Build the index once at import time
_algebra_rag = AlgebraRAG()

@tool("AlgebraFormulaSearchTool")
def algebra_formula_search_tool(query: str) -> str:
    """
    Search algebra PDFs for relevant formulas and explanations using RAG.
    Input: a natural-language question about algebra.
    Output: an answer plus short source snippets.
    """
    answer, snippets = _algebra_rag.query(query)

    sources_text = "\n\nSources:\n" + "\n\n---\n".join(snippets) if snippets else ""
    return answer + sources_text
