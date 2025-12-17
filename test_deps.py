# test_deps.py
import sys

def check_modules(mod_names):
    print("=== Python & Environment Check ===")
    print("Python version:", sys.version)
    print()

    for name in mod_names:
        try:
            __import__(name)
            print(f"[OK]   {name}")
        except Exception as e:
            print(f"[FAIL] {name}  ->  {e!r}")


if __name__ == "__main__":
    modules_to_check = [
        "crewai",
        "chromadb",
        "langchain_community",
        "langchain_text_splitters",
        "langchain_classic",
        "langchain_core",
        "huggingface_hub",
        "dotenv",          # python-dotenv
        "pydantic",
        "reportlab",       # for PDF generation (optional)
        "litellm",         # used internally by CrewAI's LLM wrapper
    ]

    check_modules(modules_to_check)
