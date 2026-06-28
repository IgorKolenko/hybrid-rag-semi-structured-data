import json
import subprocess
from pathlib import Path

from retriever import build_retriever_from_existing_qdrant
from advanced_rag import question_answering

PROJECT_ROOT = Path(__file__).resolve().parent
CLASSIFIER_SCRIPT = PROJECT_ROOT / "advanced_rag_question_classifier.py"

def classification_with_bert_from_other_env(question: str) -> str:

    hybrid_rag_python = r"E:\anaconda\envs\hybridragenv\python.exe"

    result = subprocess.run(
        [
            hybrid_rag_python,
            str(CLASSIFIER_SCRIPT),
            question
        ],
        capture_output=True,
        text=True,
        check=False
    )
    print(result.stdout)
    print(result.stderr)

    if result.returncode != 0:
        raise RuntimeError("Classifier subprocess failed. See STDERR above.")

    stdout = result.stdout.strip()
    data = json.loads(stdout.splitlines()[-1])
    return data["classification"]

def advanced_rag_pipeline(question):
    classification = classification_with_bert_from_other_env(question)
    print("Classification:", classification)

    if classification == "Metadata-Only Questions":
        retriever = build_retriever_from_existing_qdrant(
            collection_name="financial-articles-hybrid-no-content",
            payload_text="headline",
            llm_model="llama3.1"
        )
    elif classification == "Content-Only Questions":
        retriever = build_retriever_from_existing_qdrant(
            collection_name="financial-articles-hybrid-only-content",
            payload_text="headline",
            llm_model="qwen3:8b"
        )
    elif classification == "Hybrid / Filtered + Content Questions":
        retriever = build_retriever_from_existing_qdrant(
            collection_name="financial-articles-hybrid-fullpayload",
            payload_text="headline",
            llm_model="llama3.1"
        )
    else:
        raise ValueError(f"Unknown classification: {classification}")

    print("QA response:", question_answering(question, retriever))

if __name__ == "__main__":
    question = input("Enter a question for the Advanced RAG model: ").strip()
    advanced_rag_pipeline(question)