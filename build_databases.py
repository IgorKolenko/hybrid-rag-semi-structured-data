import json
from pathlib import Path
from typing import Optional
from uuid import uuid4

import pandas as pd
from langchain_ollama import OllamaEmbeddings
from qdrant_client import QdrantClient, models
from dateparser import parse as date_parse
from neo4j import GraphDatabase


def csv_to_dataframe(
    csv_path: str,
    separator: str = "|",
    parse_json_columns: Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    Reads a CSV file and returns it as a pandas DataFrame.

    The CSV is expected to use | as the separator.
    Optionally parses columns that contain JSON values, such as journalists.
    """

    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(
        csv_path,
        sep=separator,
        encoding="utf-8",
    )

    if parse_json_columns:
        for column in parse_json_columns:
            if column in df.columns:
                df[column] = df[column].apply(
                    lambda value: json.loads(value)
                    if pd.notna(value) and isinstance(value, str) and value.strip()
                    else value
                )

    return df

def store_articles_embed_headline_with_content(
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
        text = row['content']
        headline = row['headline'].lower()
        combined_text = f"{headline}: {text}"
        # Embed the text (returns a list; take the first vector)
        vector = embeddings.embed_documents([combined_text])[0]
        
        # Process the list of journalists, ensuring non-empty entries are kept
        journalists = [j for j in row["journalists"] if j != ""]
        
        # Create a unique ID for the Qdrant point
        point_id = str(uuid4())
        
        # Build the payload including the additional attributes
        payload = {
            "headline": row['headline'].lower(),
            "date": row['date'],
            "journalists": journalists,
            "content": text,
            "publisher": row.get("publisher"),
            "likes": row.get("likes"),
            "dislikes": row.get("dislikes"),
            "shares": row.get("shares")
        }
        
        point = models.PointStruct(id=point_id, vector=vector, payload=payload)
        points_to_upsert.append(point)
    
    # 5. Batch upsert all points into the Qdrant collection
    if points_to_upsert:
        client.upsert(collection_name=collection_name, points=points_to_upsert)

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


def migrate_collection_full_payload(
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

def create_neo4j_graph(uri, user, password, df):
    """
    Connect to Neo4j, iterate over the DataFrame, and create nodes + relationships.
    """
    driver = GraphDatabase.driver(uri, auth=(user, password))
    
    # Cypher query that merges the headline, creates separate nodes for stats,
    # and then creates the date, publisher, journalist, likes, dislikes and shares relationships.
    cypher_query = """
    MERGE (h:Headline {title: $headline})
    WITH h
    // Create separate nodes for likes, dislikes, and shares with their counts
    CREATE (l:Likes {count: $likes})
    CREATE (d:Dislikes {count: $dislikes})
    CREATE (s:Shares {count: $shares})
    MERGE (h)-[:HAS_LIKES]->(l)
    MERGE (h)-[:HAS_DISLIKES]->(d)
    MERGE (h)-[:HAS_SHARES]->(s)
    
    // Merge a Date node using the ISO date format and create a relationship
    MERGE (dt:Date {date: date($iso_date)})
    MERGE (h)-[:PUBLISHED_ON]->(dt)
    
    // For each journalist, merge a Journalist node and create a relationship
    FOREACH (journalistName IN $journalists |
        MERGE (j:Journalist {name: journalistName})
        MERGE (h)-[:WRITTEN_BY]->(j)
    )
    
    // Merge the Publisher node and create a relationship
    MERGE (p:Publisher {name: $publisher})
    MERGE (h)-[:PUBLISHED_BY]->(p)
    """
    
    with driver.session() as session:
        # Optionally clear the database before adding new data
        session.run("MATCH (n) DETACH DELETE n")
        
        for _, row in df.iterrows():
            # Parse the date and convert it into ISO 8601 format (YYYY-MM-DD)
            parsed_date = date_parse(row["Date"])
            iso_date_str = parsed_date.date().isoformat() if parsed_date else None
            
            # Normalize the list of journalists to lower case, skipping empty entries
            journalists = [j.lower() for j in row["Journalists"] if j != ""]
            
            # Debug prints to verify row information
            print("Headline: " + row["Headline"])
            print("ISO Date: " + iso_date_str)
            print("Journalists: " + str(journalists))
            print("Publisher: " + row["Publisher"].lower())
            print("Likes: " + str(row["Likes"]))
            print("Dislikes: " + str(row["Dislikes"]))
            print("Shares: " + str(row["Shares"]))
            print()
            
            # Execute the Cypher query with parameters from the current row
            session.run(
                cypher_query,
                {
                    "headline": row["Headline"].lower(),
                    "iso_date": iso_date_str,
                    "journalists": journalists,
                    "publisher": row["Publisher"].lower(),
                    "likes": row["Likes"],
                    "dislikes": row["Dislikes"],
                    "shares": row["Shares"],
                },
            )
    
    driver.close()


if __name__ == "__main__":
    df = csv_to_dataframe(
        csv_path="database.csv",
        parse_json_columns=["journalists"]
    )

    store_articles_embed_headline_with_content(df)
    migrate_collection_full_payload()
    migrate_collection_without_content()

    uri = "[enter database url here]" 
    user = "[enter username here]"  
    password = "[enter password here]"

    create_neo4j_graph(
        uri=uri,
        user=user,
        password=password,
        df=df
    )

