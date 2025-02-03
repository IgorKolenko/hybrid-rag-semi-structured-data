import os
import logging
from lightrag import LightRAG, QueryParam
from lightrag.llm import ollama_model_complete, ollama_embedding
from lightrag.utils import EmbeddingFunc

def get_local_and_global_answers(dataset):
    """
    Receives a dataset of question–answer pairs (or any structure where each row has 'question'),
    queries LightRAG in both local and global modes for each question, and 
    returns a dict mapping:
    
        question -> { "local_answer": "...", "global_answer": "..." }
    """
    WORKING_DIR = "./university_of_notre_dame"

    # Ensure the directory exists
    if not os.path.exists(WORKING_DIR):
        os.mkdir(WORKING_DIR)
    
    # Optional: Configure logging once
    logging.basicConfig(format="%(levelname)s:%(message)s", level=logging.INFO)

    # Initialize LightRAG
    rag = LightRAG(
        working_dir=WORKING_DIR,
        llm_model_func=ollama_model_complete,
        llm_model_name="gemma2:2b",
        llm_model_max_async=4,
        llm_model_max_token_size=32768,
        llm_model_kwargs={
            "host": "http://localhost:11434",
            "options": {"num_ctx": 32768}
        },
        embedding_func=EmbeddingFunc(
            embedding_dim=768,
            max_token_size=8192,
            func=lambda texts: ollama_embedding(
                texts, embed_model="nomic-embed-text", host="http://localhost:11434"
            ),
        ),
    )

    results = {}
    
    # For each record in the dataset, query LightRAG locally and globally
    for data in dataset:
        question = data["question"]  # Pull the question field from your dataset row
        
        local_answer = rag.query(question, param=QueryParam(mode="local")).strip()
        global_answer = rag.query(question, param=QueryParam(mode="global")).strip()

        # Store the answers in a dictionary, keyed by the question
        results[question] = {
            "local_answer": local_answer,
            "global_answer": global_answer
        }

    return results

if __name__ == "__main__":
    question = "What is the Grotto at Notre Dame?"
    local_ans, global_ans = get_local_and_global_answers(question)
    print("Local answer:", local_ans)
    print("Global answer:", global_ans)