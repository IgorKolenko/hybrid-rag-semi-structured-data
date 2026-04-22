import json
from uuid import uuid4

from qdrant_client import QdrantClient, models
from langchain_ollama import OllamaEmbeddings


def combine_payload(payload: dict) -> str:
    """
    Combines the payload dictionary into a single string.
    Each key/value pair is concatenated into a human-readable format.
    
    :param payload: Dictionary containing the payload.
    :return: A string representing the full payload.
    """
    parts = []
    for key, value in payload.items():
        if isinstance(value, list):
            part = f"{key}: " + ", ".join(str(item) for item in value if item)
        else:
            part = f"{key}: {value}"
        parts.append(part)
    return " | ".join(parts)


def migrate_collection(
    old_collection: str = "financial-articles",
    new_collection: str = "financial-articles-fullpayload",
    qdrant_host: str = "localhost",
    qdrant_port: int = 6333,
    model_name: str = "nomic-embed-text",
    vector_size: int = 768,
    scroll_limit: int = 2000
):
    """
    Reads all points from old_collection, then creates a new collection
    where the vector is computed over the entire payload (all its fields).
    
    :param old_collection: Name of the existing Qdrant collection.
    :param new_collection: Name of the new collection to create.
    :param qdrant_host: Qdrant host.
    :param qdrant_port: Qdrant port.
    :param model_name: The embedding model name to use.
    :param vector_size: Dimensionality of the embedding vectors.
    :param scroll_limit: Number of points to retrieve in one scroll call.
    """
    # Instantiate the embedding model and Qdrant client.
    embeddings = OllamaEmbeddings(model=model_name)
    client = QdrantClient(host=qdrant_host, port=qdrant_port)

    # Create or ensure the new collection exists.
    client.create_collection(
        collection_name=new_collection,
        vectors_config=models.VectorParams(
            size=vector_size,
            distance=models.Distance.COSINE
        )
    )
    print(f"Collection '{new_collection}' is ready.")

    # Retrieve all points from the old collection in a single scroll call.
    scroll_resp = client.scroll(
        collection_name=old_collection,
        limit=scroll_limit,
        with_payload=True
    )
    # Unpack points from the returned tuple.
    points, _ = scroll_resp  
    print(f"Retrieved {len(points)} points from '{old_collection}'.")

    # Prepare new points using a full-payload embedding.
    new_points = []
    for point in points:
        payload = point.payload
        full_text = combine_payload(payload)
        print()
        print(full_text)
        print()
        # Compute a new vector over the combined full payload.
        vector = embeddings.embed_documents([full_text])[0]
        new_point = models.PointStruct(id=point.id, vector=vector, payload=payload)
        new_points.append(new_point)

    # Batch upsert new points into the new collection.
    if new_points:
        batch_size = 100
        for i in range(0, len(new_points), batch_size):
            batch = new_points[i : i + batch_size]
            client.upsert(collection_name=new_collection, points=batch)
            print(f"Upserted batch {i} to {i + len(batch)} into '{new_collection}'.")
    
    print("Migration complete.")

def migrate_collection_without_content(
    old_collection: str = "financial-articles",
    new_collection: str = "financial-articles-no-content",
    qdrant_host: str = "localhost",
    qdrant_port: int = 6333,
    model_name: str = "nomic-embed-text",
    vector_size: int = 768,
    scroll_limit: int = 2000 
):
    """
    Reads all points from old_collection, then creates a new collection
    where the vector is computed over the entire payload (excluding the 'content' field).
    
    :param old_collection: Name of the existing Qdrant collection.
    :param new_collection: Name of the new collection to create.
    :param qdrant_host: Qdrant host.
    :param qdrant_port: Qdrant port.
    :param model_name: The embedding model name to use.
    :param vector_size: Dimensionality of the embedding vectors.
    :param scroll_limit: Number of points to retrieve in one scroll call.
    """
    # Initialize embeddings and Qdrant client
    embeddings = OllamaEmbeddings(model=model_name)
    client = QdrantClient(host=qdrant_host, port=qdrant_port)

    # Create the new collection if it doesn't exist
    client.create_collection(
        collection_name=new_collection,
        vectors_config=models.VectorParams(
            size=vector_size,
            distance=models.Distance.COSINE
        )
    )
    print(f"Collection '{new_collection}' is ready.")

    # Scroll through all points in the old collection
    scroll_resp = client.scroll(
        collection_name=old_collection,
        limit=scroll_limit,
        with_payload=True
    )
    points, _ = scroll_resp
    print(f"Retrieved {len(points)} points from '{old_collection}'.")

    new_points = []
    for point in points:
        # Extract payload and remove the 'content' field if present
        original_payload = point.payload or {}
        filtered_payload = {k: v for k, v in original_payload.items() if k != 'content'}

        # Combine remaining payload fields into text for embedding
        full_text = combine_payload(filtered_payload)
        print(f"Embedding payload for point ID {point.id}: {full_text}")

        # Generate new embedding
        vector = embeddings.embed_documents([full_text])[0]

        # Prepare the new point with filtered payload
        new_point = models.PointStruct(
            id=point.id,
            vector=vector,
            payload=filtered_payload
        )
        new_points.append(new_point)

    # Upsert in batches
    if new_points:
        batch_size = 100
        for i in range(0, len(new_points), batch_size):
            batch = new_points[i: i + batch_size]
            client.upsert(collection_name=new_collection, points=batch)
            print(f"Upserted batch {i} to {i + len(batch)} into '{new_collection}'.")

    print("Migration complete.")


if __name__ == "__main__":
    migrate_collection_without_content()
    migrate_collection()