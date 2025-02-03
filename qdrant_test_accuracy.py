from datasets import load_dataset
from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models
from uuid import uuid4
from langchain_community.llms import Ollama
from langchain.chains import create_retrieval_chain, LLMChain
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

client = QdrantClient(host="localhost", port=6333)

vectorstore = QdrantVectorStore(client=client,
                     collection_name="university_of_notre_dame",
                     embedding=embeddings)

qa_template = """

You are an assistant for question-answering tasks. \
Use the following pieces of retrieved context to answer the question. \
Answer the question only with the needed answer, do not give additional information and do not write full sentences. \
If you don't know the answer, just say that you don't know. \


Question: {input}
Context: {context}

Answer:

"""

eval_template = """

You are an evaluator for evaluating answers. \
Evaluate if the answer is correct based on the ground truth. \
Answer the question only with yes if the answer is correct and no if it is not. \
Do not give any other answer except yes or no. \


Answer: {answer}
Ground truth: {ground_truth}

Answer:

"""

retriever = vectorstore.as_retriever()

prompt = ChatPromptTemplate.from_template(qa_template)
combine_docs_chain = create_stuff_documents_chain(model, prompt)
retrieval_chain = create_retrieval_chain(retriever, combine_docs_chain)

# Create chain for evaluation
eval_prompt = ChatPromptTemplate.from_template(eval_template)
evaluation_chain = LLMChain(llm=model, prompt=eval_prompt)

# Use the standard "squad" dataset name
dataset = load_dataset("squad", split="train")
    
# Filter to keep only the rows whose title is "University_of_Notre_Dame"
filtered_dataset = dataset.filter(lambda x: x["title"] == "University_of_Notre_Dame")
print("Num of rows: " + str(len(filtered_dataset)))

positive_num = 0

for data in filtered_dataset:
    question = data["question"]
    ground_truth = data["answers"]["text"][0]
    answer_result = retrieval_chain.invoke({"input": question})
    answer = answer_result["answer"]
    evaluation_result = evaluation_chain.run(answer=answer, ground_truth=ground_truth)
    evaluation_result = evaluation_result.strip()
    print(evaluation_result)
    if evaluation_result.startswith("Yes"):
        positive_num += 1

print("Total num: " + str(len(filtered_dataset)))
print("Positive num: " + str(positive_num))

ration = positive_num / len(filtered_dataset)
print("Ratio: " + str(ration))
