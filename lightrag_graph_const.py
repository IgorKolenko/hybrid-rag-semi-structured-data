import asyncio
import os
import inspect
import logging
from lightrag import LightRAG, QueryParam
from lightrag.llm import ollama_model_complete, ollama_embedding
from lightrag.utils import EmbeddingFunc

def graph_const(paragraphs):
    WORKING_DIR = "./university_of_notre_dame"

    logging.basicConfig(format="%(levelname)s:%(message)s", level=logging.INFO)

    if not os.path.exists(WORKING_DIR):
        os.mkdir(WORKING_DIR)

    rag = LightRAG(
        working_dir=WORKING_DIR,
        llm_model_func=ollama_model_complete,
        llm_model_name="gemma2:2b",
        llm_model_max_async=4,
        llm_model_max_token_size=32768,
        llm_model_kwargs={"host": "http://localhost:11434", "options": {"num_ctx": 32768}},
        embedding_func=EmbeddingFunc(
            embedding_dim=768,
            max_token_size=8192,
            func=lambda texts: ollama_embedding(
                texts, embed_model="nomic-embed-text", host="http://localhost:11434"
            ),
        ),
    )
    rag.insert(paragraphs)

    print("What is the Grotto at Notre Dame?")
    print(
        rag.query("What is the Grotto at Notre Dame?", param=QueryParam(mode="global"))
    )
    print(
        rag.query("What is the Grotto at Notre Dame?", param=QueryParam(mode="local"))
    )

    print("What is the daily student paper at Notre Dame called?")
    print(
        rag.query("What is the daily student paper at Notre Dame called?", param=QueryParam(mode="global"))
    )
    print(
        rag.query("What is the daily student paper at Notre Dame called?", param=QueryParam(mode="local"))
    )

    print("How many BS level degrees are offered in the College of Engineering at Notre Dame?")
    print(
        rag.query("How many BS level degrees are offered in the College of Engineering at Notre Dame?", param=QueryParam(mode="global"))
    )
    print(
        rag.query("How many BS level degrees are offered in the College of Engineering at Notre Dame?", param=QueryParam(mode="local"))
    )

    print("Which program at Notre Dame offers a Master of Education degree?")
    print(
        rag.query("Which program at Notre Dame offers a Master of Education degree?", param=QueryParam(mode="global"))
    )
    print(
        rag.query("Which program at Notre Dame offers a Master of Education degree?", param=QueryParam(mode="local"))
    )

    print("In what year was the Theodore M. Hesburgh Library at Notre Dame finished?")
    print(
        rag.query("In what year was the Theodore M. Hesburgh Library at Notre Dame finished?", param=QueryParam(mode="global"))
    )
    print(
        rag.query("In what year was the Theodore M. Hesburgh Library at Notre Dame finished?", param=QueryParam(mode="local"))
    )

