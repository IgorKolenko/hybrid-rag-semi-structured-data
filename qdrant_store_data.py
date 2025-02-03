import pandas as pd
from uuid import uuid4

from qdrant_client import QdrantClient, models
from langchain_ollama import OllamaEmbeddings

def store_articles_one_by_one_in_qdrant(
    df, 
    collection_name="financial-articles", 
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
    :param text_column: Name of the column in `df` that has the text to be embedded.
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

    # 4. Loop over each row in the DataFrame
    points_to_upsert = []
    for index, row in df.iterrows():
        # Get the text/article from the row
        text = row['Article']
        # Embed this single piece of text (returns a list of vectors, so take [0])
        vector = embeddings.embed_documents([text])[0]

        journalists = row["Journalists"]
        journalists = [j for j in journalists if j != ""]

        # Create a Qdrant point
        point_id = str(uuid4())
        payload = {
            "headline": row['Headline'],
            "date": row['Date'],
            "journalists": journalists,
            "content": text
        }
        point = models.PointStruct(id=point_id, vector=vector, payload=payload)

        # Append it to a list for batch upsert (optional; you could also upsert directly)
        points_to_upsert.append(point)

    # 5. Upsert all points in a single batch
    if points_to_upsert:
        client.upsert(collection_name=collection_name, points=points_to_upsert)

if __name__ == "__main__":
    # Example usage:
    df = pd.read_parquet('financial-news-data/financial_data.parquet.gzip')
    df_small = df.head(500)
    
    store_articles_one_by_one_in_qdrant(df_small)
