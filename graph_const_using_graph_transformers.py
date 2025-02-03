from langchain_community.graphs import Neo4jGraph
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_ollama import ChatOllama
from langchain_core.documents import Document


def graph_transformer_construct(paragraphs):
    # Neo4j connection details
    uri = "neo4j+s://59e1fbcc.databases.neo4j.io" 
    user = "neo4j"  
    password = "dJh9qh5q5RNpeHh6zJyu7K9vfbBccgwG3Az5s9iSI_c"

    llm = ChatOllama(model="mistral", temperature=0)
    llm_transformer = LLMGraphTransformer(llm=llm)
    graph = Neo4jGraph(
        url=uri, username=user, password=password
    )

    print("Starting graph construction")

    documents = [Document(page_content=paragraph) for paragraph in paragraphs]
    graph_documents = llm_transformer.convert_to_graph_documents(documents)

    graph.add_graph_documents(graph_documents)
    print("Graph construction completed")


