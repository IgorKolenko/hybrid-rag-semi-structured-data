from neo4j import GraphDatabase

# 1. Configure your database connection here
URI = "neo4j+s://59e1fbcc.databases.neo4j.io"
USER = "neo4j"
PASSWORD = "dJh9qh5q5RNpeHh6zJyu7K9vfbBccgwG3Az5s9iSI_c"

# 2. Create a driver instance
driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD))

# 3. Define a function to create the knowledge graph
def create_knowledge_graph():

    with driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")

    # Open a session to run queries
    with driver.session() as session:
        # ---------------------------------------------------------
        # (Optional) Clear existing data
        # ---------------------------------------------------------
        session.run("MATCH (n) DETACH DELETE n")

        # ---------------------------------------------------------
        # Create Nodes
        # ---------------------------------------------------------
        # Here we simply run CREATE queries with parameters or direct property sets
        session.run("""
            CREATE (a:Person { name: 'Alice', age: 30 })
        """)
        session.run("""
            CREATE (b:Person { name: 'Bob', age: 25 })
        """)
        session.run("""
            CREATE (c:City { name: 'Paris', country: 'France' })
        """)

        # ---------------------------------------------------------
        # Create Relationships
        # ---------------------------------------------------------
        session.run("""
            MATCH (a:Person {name: 'Alice'}), (b:Person {name: 'Bob'})
            CREATE (a)-[:KNOWS]->(b)
        """)
        session.run("""
            MATCH (b:Person {name: 'Bob'}), (c:City {name: 'Paris'})
            CREATE (b)-[:LIVES_IN]->(c)
        """)

        print("Knowledge graph created successfully in your external Neo4j database!")

# 4. Execute the function
if __name__ == "__main__":
    create_knowledge_graph()
    # Close the driver once you're done
    driver.close()
