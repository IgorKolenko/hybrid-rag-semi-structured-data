from qdrant_client import models, QdrantClient
from langchain_ollama import OllamaEmbeddings
import numpy as np
import random

def qdrant_search_articles(
    question,
    collection_name="financial-articles-embedded-headline-and-content", 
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
    collection_name="financial-articles-embedded-headline-and-content", 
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

def verify_qdrant_vectorization_random(
    collection_name="financial-articles-new",
    qdrant_host="localhost",
    qdrant_port=6333,
    model_name="nomic-embed-text",
    threshold=0.999,
    sample_size=50
):
    """
    Fetch a random article from Qdrant, re-embed its content,
    and compare with the stored vector.

    :param sample_size: number of points to fetch before picking random one
    """

    # 1. Init client + embedding model
    client = QdrantClient(host=qdrant_host, port=qdrant_port)
    embeddings = OllamaEmbeddings(model=model_name)

    # 2. Fetch a batch of points
    points, _ = client.scroll(
        collection_name=collection_name,
        limit=sample_size,
        with_vectors=True,
        with_payload=True
    )

    if not points:
        raise ValueError("No points found in collection.")

    # 3. Pick random point
    point = random.choice(points)

    stored_vector = np.array(point.vector)
    content = point.payload.get("content")

    if not content:
        raise ValueError("No content found in payload.")

    # 4. Re-embed content
    new_vector = np.array(embeddings.embed_documents([content])[0])

    # 5. Compute cosine similarity
    similarity = np.dot(stored_vector, new_vector) / (
        np.linalg.norm(stored_vector) * np.linalg.norm(new_vector)
    )

    # 6. Check if "same"
    is_same = similarity >= threshold

    print(f"Random point ID: {point.id}")
    print(f"Cosine similarity: {similarity}")
    print(f"Vectors match (threshold={threshold}): {is_same}")

    return similarity, is_same

def question_to_article_similarity(
    question: str,
    headline: str,
    collection_name="financial-articles-embedded-headline-and-content",
    qdrant_host="localhost",
    qdrant_port=6333,
    model_name="nomic-embed-text"
):
    """
    Finds an article by headline in Qdrant and computes cosine similarity
    between the question embedding and the stored article vector.
    """

    # 1. Init
    client = QdrantClient(host=qdrant_host, port=qdrant_port)
    embeddings = OllamaEmbeddings(model=model_name)

    # IMPORTANT: match how you stored headline (you used .lower())
    headline = headline.lower()

    # 2. Search for point by payload (exact match)
    hits = client.scroll(
        collection_name=collection_name,
        with_vectors=True,
        with_payload=True,
        scroll_filter={
            "must": [
                {
                    "key": "headline",
                    "match": {"value": headline}
                }
            ]
        },
        limit=1
    )[0]

    if not hits:
        raise ValueError(f"No article found with headline: {headline}")

    point = hits[0]

    article_vector = np.array(point.vector)

    # 3. Embed question
    question_vector = np.array(embeddings.embed_query(question))

    # 4. Cosine similarity
    similarity = np.dot(article_vector, question_vector) / (
        np.linalg.norm(article_vector) * np.linalg.norm(question_vector)
    )

    print(f"Headline: {headline}")
    print(f"Question: {question}")
    print(f"Cosine similarity: {similarity}")

    return similarity

if __name__ == "__main__":
    #verify_qdrant_vectorization_random()
    verify_qdrant_vectorization_random()
    question = "What is stated about Microsoft sales in the articles?"
    headline = 'microsoft ceo touts company "bet" on web services'
    question_to_article_similarity(question=question.lower(), headline=headline)
    #question = "What strategic advantages would acquiring Rinker offer Cemex, particularly in the U.S. and Australian markets?"
    #filter = ["Australia's Rinker says Cemex offer undervalues it", "Anheuser-Busch Q3 profit tops view; shares rise"]
    #hits = qdrant_search_articles_with_filter(question, filter)
    
    user_question = input("Enter your question: ")
    hits = qdrant_search_articles(user_question.lower())

    for hit in hits:
        print(hit.payload["headline"], "score:", hit.score)
