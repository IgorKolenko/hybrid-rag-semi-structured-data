import pandas as pd
from uuid import uuid4

from qdrant_client import QdrantClient, models
from langchain_ollama import OllamaEmbeddings

QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
VECTOR_SIZE = 768
COLLECTION_NAME = "question-cypher-pairs"
MODEL_NAME = "nomic-embed-text"

def question_cypher_collection_creator():
    # 1. Create a Qdrant client
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

    # 2. Create (or ensure) the Qdrant collection exists
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=VECTOR_SIZE,
            distance=models.Distance.COSINE
        )
    )

def add_question_cypher_pair_to_db(question, cypher):
    """
    Embed a question and its corresponding Cypher query, then store both in the Qdrant vector database.

    This function takes a question and its associated Cypher query string,
    computes a vector embedding for the question, and upserts a new point into the configured
    Qdrant collection. The point’s payload contains both the original question text and the
    Cypher query for later retrieval or reference.
    """
    # 1. Create a Qdrant client
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

    # 2. Instantiate the embeddings model
    embeddings = OllamaEmbeddings(model=MODEL_NAME)

     # Embed the text (returns a list; take the first vector)
    vector = embeddings.embed_documents([question])[0]

    # Create a unique ID for the Qdrant point
    point_id = str(uuid4())

    #Create payload
    payload = {
        "question": question,
        "cypher": cypher
    }

    #Create and upsert point
    point = models.PointStruct(id=point_id, vector=vector, payload=payload)
    client.upsert(collection_name=COLLECTION_NAME, points=[point])

def get_similar_question_cypher(question: str):
    """
    Given a question string, this function:
      1. Embeds the question using the OllamaEmbeddings model.
      2. Searches the Qdrant vector database for the most similar vector.
      3. If the cosine similarity is at least 80%,
         returns the payload (which contains the question and cypher).
         
    Parameters:
        question (str): The input question.
        
    Returns:
        dict: A dictionary with the keys "question" and "cypher" if a similar vector is found.
        None: If no vector meets the similarity threshold.
    """
    # Create a Qdrant client
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    
    # Instantiate the embeddings model
    embeddings = OllamaEmbeddings(model=MODEL_NAME)
    
    # Embed the question; embed_documents returns a list of vectors, so we take the first one.
    query_vector = embeddings.embed_documents([question])[0]
    
    # Search the collection; limit the search to the top result and include payload in the result.
    results = client.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_vector,
        limit=1,
        with_payload=True
    )
    
    # If we have a result, check if its cosine distance indicates at least 80% similarity.
    if results:
        top_result = results[0]
        print("Top question - cypher pair: ", top_result)
        if top_result.score >= 0.8:
            return top_result.payload
            
    return None

if __name__ == "__main__":
    question_cypher_collection_creator()