# test_env.py
import os
from pathlib import Path
from dotenv import load_dotenv
def main() -> None:
    """
    Simple sanity check to confirm that .env variables are loaded correctly.

    ✅ When your environment is correctly configured, you should see something like:

        MISTRAL_MODEL_NAME: mistral/mistral-small-latest
        MISTRAL_API_KEY set?  True
        HF_MODEL_NAME: mistralai/Mistral-7B-Instruct-v0.2   (or None if you don't set it)
        HF_API_KEY set?  True
        OPENAI_API_KEY: None

    - MISTRAL_MODEL_NAME must include the 'mistral/' prefix for LiteLLM/CrewAI.
    - HF_API_KEY must be True (set) for the RAG Hugging Face client to work.
    - HF_MODEL_NAME is optional; if not set, your code will use its default.
    - OPENAI_API_KEY is expected to be None in this project.
    """

    project_dir = Path(__file__).resolve().parent
    load_dotenv(dotenv_path=project_dir / ".env")

    mistral_model = os.getenv("MISTRAL_MODEL_NAME")
    mistral_key = os.getenv("MISTRAL_API_KEY")
    hf_model = os.getenv("HF_MODEL_NAME")
    hf_key = os.getenv("HF_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")

    print("MISTRAL_MODEL_NAME:", mistral_model)
    print("MISTRAL_API_KEY set? ", bool(mistral_key))
    print("HF_MODEL_NAME:", hf_model)
    print("HF_API_KEY set? ", bool(hf_key))
    print("OPENAI_API_KEY:", openai_key)


if __name__ == "__main__":
    main()
