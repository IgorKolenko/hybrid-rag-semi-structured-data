from qdrant_client import QdrantClient
from langchain_ollama import OllamaEmbeddings
import numpy as np

def qdrant_search_articles(
    question,
    collection_name="financial-articles", 
    qdrant_host="localhost",
    qdrant_port=6333,
    model_name="nomic-embed-text",
):
    """
    Perform a semantic vector search against a Qdrant collection of articles.

    Given a question, this function embeds the question
    using the specified embedding model and queries the Qdrant vector database
    to find the most similar articles.
    """
    client = QdrantClient(host=qdrant_host, port=qdrant_port)
    embeddings = OllamaEmbeddings(model=model_name)

    hits = client.query_points(
        collection_name=collection_name,
        query=embeddings.embed_documents(question)[0],
        limit=5,
    ).points

    return hits

def qdrant_search_articles_with_filter(
    question,
    filter,
    collection_name="financial-articles", 
    qdrant_host="localhost",
    qdrant_port=6333,
    model_name="nomic-embed-text",
):
    """
    Perform a semantic vector search on a Qdrant collection of articles, with an additional
    filter on article headlines.

    Given a question, this function embeds the question using the specified
    embedding model and queries the Qdrant vector database to find the most similar articles.
    Only articles whose `headline` field matches any of the provided filter terms are returned.
    """
    client = QdrantClient(host=qdrant_host, port=qdrant_port)
    embeddings = OllamaEmbeddings(model=model_name)

    hits = client.search(
        collection_name=collection_name,
        query_vector=embeddings.embed_documents(question)[0],
        limit=5,
        query_filter={
            "must": [{"key": "headline", "match": {"any": filter}}]
        }
    )

    return hits
