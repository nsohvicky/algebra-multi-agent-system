# test_rag.py

from algebra_rag import AlgebraRAG

rag = AlgebraRAG()
answer, sources = rag.query("What is the quadratic formula?")
print("ANSWER:\n", answer)
print("\nSOURCES:")
for s in sources:
    print("-", s[:200], "...")
