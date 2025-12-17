# AI Multi-Agent System for Algebra Formula Enquiry

Multi-agent AI assistant that answers algebra formula questions using
Retrieval-Augmented Generation (RAG) over algebra PDFs.

## Architecture

- Pipeline: Router → RAG (Retriever) → Summarizer → Reflection
- Multi-agent design with separate agents for routing, retrieval, summarization, and evaluation
- RAG over algebra PDFs using embeddings + ChromaDB
- Mistral LLM used for routing, answer generation, summarization, and reflection

## How to run

1. (Optional) Create a conda environment from `env/environment.yml`.
2. Create a `.env` file in this folder with your API keys (MISTRAL_API_KEY, HF_API_KEY, etc.).
3. In a terminal, run:

   ```bash
   python main.py
