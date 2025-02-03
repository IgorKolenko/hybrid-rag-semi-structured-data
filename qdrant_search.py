from qdrant_client import models, QdrantClient
from langchain_ollama import OllamaEmbeddings

def qdrant_search_articles(
    question,
    collection_name="financial-articles", 
    qdrant_host="localhost",
    qdrant_port=6333,
    model_name="nomic-embed-text",
):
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

if __name__ == "__main__":
    question = "What strategic advantages would acquiring Rinker offer Cemex, particularly in the U.S. and Australian markets?"
    filter = ["Australia's Rinker says Cemex offer undervalues it", "Anheuser-Busch Q3 profit tops view; shares rise"]
    hits = qdrant_search_articles_with_filter(question, filter)

    for hit in hits:
        print(hit.payload, "score:", hit.score)
