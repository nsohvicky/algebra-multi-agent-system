import os
from dotenv import load_dotenv
from crewai import LLM

class Config:
    """Loads environment variables and configures the LLM"""

    def __init__(self):
        load_dotenv()
        self.api_key = os.getenv("MISTRAL_API_KEY")
        self.model = os.getenv("MISTRAL_MODEL_NAME")

        # 🔍 Add this line:
        print("DEBUG Config: MISTRAL_MODEL_NAME at runtime =", repr(self.model))

        os.environ["MISTRAL_API_KEY"] = self.api_key or ""
        os.environ["MISTRAL_MODEL_NAME"] = self.model or ""

    def get_llm(self):
        """Returns initialized LLM"""
        return LLM(api_key=self.api_key, model=self.model)
