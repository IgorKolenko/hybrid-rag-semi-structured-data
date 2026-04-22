import pandas as pd
from dateparser import parse as date_parse  # or use datetime.strptime
from neo4j import GraphDatabase
import json
from qdrant_client import QdrantClient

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
    df = pd.read_parquet('financial-news-data/financial_data.parquet.gzip')
    df_small = df.head(2000)
    uri = "neo4j+s://1ef00602.databases.neo4j.io" 
    user = "1ef00602"  
    password = "QqBzgi3Is5zmz14a01Clhi0X9ie5Uhkk7nfiJeULaO0"

    df_small = enrich_dataframe_from_qdrant(df_small)



    print(list(df_small.columns))
    print(df_small.iloc[0])

    create_neo4j_graph(
        uri=uri,
        user=user,
        password=password,
        df=df_small
    )
    
    print("Neo4j graph creation completed!")
