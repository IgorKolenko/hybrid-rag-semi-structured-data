import pandas as pd
from dateparser import parse as date_parse  # or use datetime.strptime
from neo4j import GraphDatabase
import json

def create_neo4j_graph(uri, user, password, df):
    """
    Connect to Neo4j, iterate over the DataFrame, and create nodes + relationships.
    """
    
    driver = GraphDatabase.driver(uri, auth=(user, password))
    
    # Cypher query that creates/merges the nodes and relationships for each row
    cypher_query = """
    MERGE (h:Headline {title: $headline})
    
    // Store the date without time as a Neo4j date
    MERGE (d:Date {date: date($iso_date)})
    
    FOREACH (journalistName IN $journalists |
        MERGE (j:Journalist {name: journalistName})
        MERGE (h)-[:WRITTEN_BY]->(j)
    )
    
    MERGE (h)-[:PUBLISHED_ON]->(d)
    """
    
    with driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")
        for _, row in df.iterrows():
            # Convert the date string into ISO 8601 and extract only the date (YYYY-MM-DD)
            parsed_date = date_parse(row["Date"])
            iso_date_str = parsed_date.date().isoformat() if parsed_date else None
            
            # Ensure journalists is a list
            journalists = row["Journalists"]
            journalists = [j.lower() for j in journalists if j != ""]
            print("Headline: " + row["Headline"])
            print("iso_date: " + iso_date_str)
            print("journalists: " + str(journalists))
            print()
            
            # Pass parameters to the Cypher query
            session.run(
                cypher_query,
                {
                    "headline": row["Headline"],
                    "iso_date": iso_date_str,
                    "journalists": journalists,
                },
            )

    driver.close()

if __name__ == "__main__":
    df = pd.read_parquet('financial-news-data/financial_data.parquet.gzip')
    df_small = df.head(500)
    uri = "neo4j+s://59e1fbcc.databases.neo4j.io" 
    user = "neo4j"  
    password = "dJh9qh5q5RNpeHh6zJyu7K9vfbBccgwG3Az5s9iSI_c"

    create_neo4j_graph(
        uri=uri,
        user=user,
        password=password,
        df=df_small
    )
    
    print("Neo4j graph creation completed!")
