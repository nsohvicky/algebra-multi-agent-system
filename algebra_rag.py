# algebra_rag.py

import os
from pathlib import Path
from typing import Any, List, Optional, Tuple

from dotenv import load_dotenv


from langchain.document_loaders import DirectoryLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings

from langchain_community.vectorstores import Chroma
from langchain_classic.chains import RetrievalQA
from langchain_core.language_models import LLM
from huggingface_hub import InferenceClient
from pydantic import Field


# ---------- Environment & paths ----------

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"         # <- put algebra PDFs here
DOTENV_PATH = PROJECT_DIR / ".env"

load_dotenv(dotenv_path=DOTENV_PATH)

HF_API_TOKEN = os.getenv("HF_API_KEY")
HF_MODEL_NAME = os.getenv("HF_MODEL_NAME", "mistralai/Mistral-7B-Instruct-v0.2")

if not HF_API_TOKEN:
    print("WARNING: HF_API_KEY not found in .env. RAG will not work until you set it.")


# ---------- Hugging Face LLM wrapper (from your RAG example, adapted) ----------

class HuggingFaceInferenceLLM(LLM):
    """Custom LLM wrapper for Hugging Face InferenceClient, used inside RAG."""

    api_token: str
    model_name: str
    max_new_tokens: int = 512
    temperature: float = 0.1

    client: Any = Field(default=None, exclude=True)

    def __init__(self, **data: Any):
        super().__init__(**data)
        object.__setattr__(
            self,
            "client",
            InferenceClient(model=self.model_name, token=self.api_token),
        )

    @property
    def _llm_type(self) -> str:
        return "huggingface_inference"

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> str:
        try:
            messages = [{"role": "user", "content": prompt}]
            response = self.client.chat_completion(
                messages=messages,
                max_tokens=self.max_new_tokens,
                temperature=self.temperature,
                stream=False,
            )
            if hasattr(response, "choices") and len(response.choices) > 0:
                return response.choices[0].message.content
            return str(response)
        except Exception as e:
            print(f"chat_completion failed, trying text_generation: {e}")
            try:
                response = self.client.text_generation(
                    prompt=prompt,
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                    return_full_text=False,
                    stream=False,
                )
                return response if isinstance(response, str) else str(response)
            except Exception as e2:
                return f"Error: {e2}"


# ---------- Algebra RAG class ----------

class AlgebraRAG:
    """
    Builds and queries a Chroma vector store over all PDFs in ./data.
    Used as the backend for the CrewAI tool.
    """

    def __init__(self):
        self.qa_chain = None
        self._build_index()

    def _build_index(self):
        if not HF_API_TOKEN:
            raise RuntimeError("HF_API_KEY is missing in .env – cannot initialize RAG.")

        print("Loading algebra PDFs from:", DATA_DIR)
        loader = DirectoryLoader(
            str(DATA_DIR),
            glob="**/*.pdf",
            loader_cls=PyPDFLoader
        )
        documents = loader.load()

        if not documents:
            raise RuntimeError(f"No PDFs found in {DATA_DIR}. Add some algebra PDFs.")

        print(f"Loaded {len(documents)} documents.")

        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100,
        )
        chunks = splitter.split_documents(documents)
        print(f"Created {len(chunks)} chunks.")

        # Embeddings + vector store
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=str(PROJECT_DIR / "chroma_db_algebra"),
        )

        retriever = vector_store.as_retriever(search_kwargs={"k": 4})

        llm = HuggingFaceInferenceLLM(
            api_token=HF_API_TOKEN,
            model_name=HF_MODEL_NAME,
            max_new_tokens=512,
            temperature=0.1,
        )

        # RetrievalQA chain
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
        )
        print("Algebra RAG initialized.")

    def query(self, question: str) -> Tuple[str, List[str]]:
        """
        Run a RAG query.
        Returns (answer, list of short source snippets).
        """
        if self.qa_chain is None:
            raise RuntimeError("RAG not initialized.")

        result = self.qa_chain.invoke({"query": question})
        answer = result["result"]
        snippets = []

        for doc in result.get("source_documents", []):
            text = doc.page_content.replace("\n", " ")
            snippets.append(text[:300])

        return answer, snippets
