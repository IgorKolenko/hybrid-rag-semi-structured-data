import re
from retriever import build_retriever_from_existing_qdrant
import ollama
import json

qa_template = """
You are an advanced AI assistant designed to answer questions based strictly on a given context.
Your goal is to provide well-explained, accurate, concise, and well-structured answers without relying on external knowledge or assumptions.

Instructions:
1. Carefully read the provided context.
2. Answer the question only using the information from the context.
3. Ensure your response is clear, precise, and well-explained.
4. Do not explicitly mention the context in your response.
5. If the answer cannot be determined from the context, respond with: "The context does not provide enough information to answer this question."
6. Do not refer to the articles by their id, refer to them by their headline if you have to. Do not mention their ids or Scorepoints ids anywhere

**Task:** 
Using the given context, which may include a financial article or details about it (such as the headline, date, journalist, or article count), provide a well-explained and accurate answer to the following question.
If the context refers to someone's writings, it means the journalists who authored the article.

**Context:** 
{context}

**Question:** 
{question}

**Answer:**
"""

def question_answering(question, retriever):
    # 1. Retrieve top-k hits
    hits = retriever.retrieve(question)

    # 2. Print out raw payloads
    print("Retriever raw payloads:")
    for hit in hits:
        payload = hit.node.extra_info
        print(payload)
        print()

    # 3. Build a single context string by serializing each payload
    contexts = []
    for hit in hits:
        payload = hit.node.extra_info
        contexts.append(json.dumps(payload, default=str))
    full_context = ", ".join(contexts)

    # 4. Plug into the QA template
    prompt = qa_template.format(question=question, context=full_context)

    # 5. Call the LLM
    resp = ollama.chat(
        model='llama3.1',
        options={"temperature": 0.3},
        messages=[{"role": "user", "content": prompt}]
    )
    answer = re.sub(r"\s*\([^)]*\)$", "", resp["message"]["content"].strip())
    return answer

if __name__ == "__main__":
    retriever = build_retriever_from_existing_qdrant(collection_name="financial-articles-hybrid-fullpayload", payload_text="headline", llm_model="llama3.1")
    question = input("Enter a question: ").strip()
    print("QA response:", question_answering(question, retriever))
