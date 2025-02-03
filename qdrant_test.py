from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models
from uuid import uuid4
from langchain_community.llms import Ollama
from langchain.chains import create_retrieval_chain
from langchain.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain_qdrant import QdrantVectorStore
from langchain_ollama import OllamaEmbeddings

embed_model = TextEmbedding("nomic-ai/nomic-embed-text-v1")
MODEL = "mistral"
model = Ollama(model=MODEL)
embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
)


id = str(uuid4())
content = "Qdrant is the best vector database!"

output = embeddings.embed_documents([content])[0]

client = QdrantClient(host="localhost", port=6333)

client.create_collection(
    collection_name="test-collection",
    vectors_config=models.VectorParams(size=768, distance=models.Distance.COSINE)
)

payload = {
    "page_content": content
}

client.upsert(
    collection_name="test-collection",
    points=[models.PointStruct(id=id, vector=output, payload=payload)],
)

vectorstore = QdrantVectorStore(client=client,
                     collection_name="test-collection",
                     embedding=embeddings)

template = """

You are an assistant for question-answering tasks. \
Use the following pieces of retrieved context to answer the question. \
If you don't know the answer, just say that you don't know. \


Question: {input}
Context: {context}

Answer:

"""

retriever = vectorstore.as_retriever()

prompt = ChatPromptTemplate.from_template(template)
combine_docs_chain = create_stuff_documents_chain(model, prompt)
retrieval_chain = create_retrieval_chain(retriever, combine_docs_chain)

result = retrieval_chain.invoke({"input": "What is the best vector database?"})

print(result)