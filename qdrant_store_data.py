import pandas as pd
from uuid import uuid4

from qdrant_client import QdrantClient, models
from langchain_ollama import OllamaEmbeddings

def store_articles_one_by_one_in_qdrant(
    df, 
    collection_name="financial-articles-new", 
    qdrant_host="localhost",
    qdrant_port=6333,
    model_name="nomic-embed-text",
    vector_size=768
):
    """
    Iterates through a DataFrame, embedding each article one at a time and 
    storing it in the specified Qdrant collection.
    
    :param df: A pandas DataFrame that contains the articles.
    :param collection_name: Name of the Qdrant collection to use.
    :param qdrant_host: Host address of the Qdrant instance.
    :param qdrant_port: Port of the Qdrant instance.
    :param model_name: Name of the Ollama model used for embeddings.
    :param vector_size: Dimensionality of the embedding vectors.
    """
    
    # 1. Instantiate the embeddings model
    embeddings = OllamaEmbeddings(model=model_name)
    
    # 2. Create a Qdrant client
    client = QdrantClient(host=qdrant_host, port=qdrant_port)
    
    # 3. Create (or ensure) the Qdrant collection exists
    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(
            size=vector_size,
            distance=models.Distance.COSINE
        )
    )
    
    # 4. Loop over each row in the DataFrame and prepare points for upsert
    points_to_upsert = []
    for index, row in df.iterrows():
        # Get the text to be embedded
        text = row['Article']
        # Embed the text (returns a list; take the first vector)
        vector = embeddings.embed_documents([text])[0]
        
        # Process the list of journalists, ensuring non-empty entries are kept
        journalists = [j for j in row["Journalists"] if j != ""]
        
        # Create a unique ID for the Qdrant point
        point_id = str(uuid4())
        
        # Build the payload including the additional attributes
        payload = {
            "headline": row['Headline'].lower(),
            "date": row['Date'],
            "journalists": journalists,
            "content": text,
            "publisher": row.get("Publisher"),
            "likes": row.get("Likes"),
            "dislikes": row.get("Dislikes"),
            "shares": row.get("Shares")
        }
        
        point = models.PointStruct(id=point_id, vector=vector, payload=payload)
        points_to_upsert.append(point)
    
    # 5. Batch upsert all points into the Qdrant collection
    if points_to_upsert:
        client.upsert(collection_name=collection_name, points=points_to_upsert)

def store_articles_embed_headline_with_content(
    df, 
    collection_name="financial-articles-embedded-headline-and-content", 
    qdrant_host="localhost",
    qdrant_port=6333,
    model_name="nomic-embed-text",
    vector_size=768
):
    """
    Iterates through a DataFrame, embedding each article one at a time and 
    storing it in the specified Qdrant collection.
    
    :param df: A pandas DataFrame that contains the articles.
    :param collection_name: Name of the Qdrant collection to use.
    :param qdrant_host: Host address of the Qdrant instance.
    :param qdrant_port: Port of the Qdrant instance.
    :param model_name: Name of the Ollama model used for embeddings.
    :param vector_size: Dimensionality of the embedding vectors.
    """
    
    # 1. Instantiate the embeddings model
    embeddings = OllamaEmbeddings(model=model_name)
    
    # 2. Create a Qdrant client
    client = QdrantClient(host=qdrant_host, port=qdrant_port)
    
    # 3. Create (or ensure) the Qdrant collection exists
    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(
            size=vector_size,
            distance=models.Distance.COSINE
        )
    )
    
    # 4. Loop over each row in the DataFrame and prepare points for upsert
    points_to_upsert = []
    for index, row in df.iterrows():
        # Get the text to be embedded
        text = row['Article']
        headline = row['Headline'].lower()
        combined_text = f"{headline}: {text}"
        # Embed the text (returns a list; take the first vector)
        vector = embeddings.embed_documents([combined_text])[0]
        
        # Process the list of journalists, ensuring non-empty entries are kept
        journalists = [j for j in row["Journalists"] if j != ""]
        
        # Create a unique ID for the Qdrant point
        point_id = str(uuid4())
        
        # Build the payload including the additional attributes
        payload = {
            "headline": row['Headline'].lower(),
            "date": row['Date'],
            "journalists": journalists,
            "content": text,
            "publisher": row.get("Publisher"),
            "likes": row.get("Likes"),
            "dislikes": row.get("Dislikes"),
            "shares": row.get("Shares")
        }
        
        point = models.PointStruct(id=point_id, vector=vector, payload=payload)
        points_to_upsert.append(point)
    
    # 5. Batch upsert all points into the Qdrant collection
    if points_to_upsert:
        client.upsert(collection_name=collection_name, points=points_to_upsert)

def enrich_dataframe_from_qdrant(df, collection_name="financial-articles"):
    """
    Fetch publisher, likes, dislikes, and shares from Qdrant
    and add them to the provided DataFrame.

    Assumes Qdrant payload contains:
        headline
        publisher
        likes
        dislikes
        shares
    """

    client = QdrantClient(
        url="http://localhost:6333"  # change if using cloud
    )

    # Retrieve all points from the collection
    points, _ = client.scroll(
        collection_name=collection_name,
        limit=10000,
        with_payload=True
    )

    # Build lookup dictionary from Qdrant
    metadata_lookup = {}

    for point in points:
        payload = point.payload

        headline = payload.get("headline")

        metadata_lookup[headline] = {
            "Publisher": payload.get("publisher"),
            "Likes": payload.get("likes"),
            "Dislikes": payload.get("dislikes"),
            "Shares": payload.get("shares"),
        }

    # Add metadata to dataframe
    df["Publisher"] = df["Headline"].map(
        lambda h: metadata_lookup.get(h.lower(), {}).get("Publisher")
    )

    df["Likes"] = df["Headline"].map(
        lambda h: metadata_lookup.get(h.lower(), {}).get("Likes")
    )

    df["Dislikes"] = df["Headline"].map(
        lambda h: metadata_lookup.get(h.lower(), {}).get("Dislikes")
    )

    df["Shares"] = df["Headline"].map(
        lambda h: metadata_lookup.get(h.lower(), {}).get("Shares")
    )

    return df

if __name__ == "__main__":
    # Example usage:
    df = pd.read_parquet('financial-news-data/financial_data.parquet.gzip')
    df_small = df.head(2000)
    df_small = enrich_dataframe_from_qdrant(df_small)
    
    store_articles_embed_headline_with_content(df_small, collection_name="financial-articles-embedded-headline-and-content-new")
