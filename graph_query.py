from langchain.chains import GraphCypherQAChain
from langchain.graphs import Neo4jGraph
from langchain_ollama import ChatOllama

# Neo4j connection details
uri = "neo4j+s://59e1fbcc.databases.neo4j.io" 
user = "neo4j"  
password = "dJh9qh5q5RNpeHh6zJyu7K9vfbBccgwG3Az5s9iSI_c"

graph = Neo4jGraph(
    url=uri, username=user, password=password
)

chain = GraphCypherQAChain.from_llm(
    ChatOllama(model="deepseek-r1:8b", temperature=0), graph=graph, verbose=True, allow_dangerous_requests=True,
)

#print(graph.schema)

graph_result = chain.run("What was Ivan Meštrović known for being?")

print(graph_result)