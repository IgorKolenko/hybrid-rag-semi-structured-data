import ollama
from qdrant_search import qdrant_search_articles
import re

qa_template = """
You are an advanced AI assistant designed to answer questions based strictly on a given context.
Your goal is to provide well-explained, accurate, concise, and well-structured answers without relying on external knowledge or assumptions.

Instructions:
1. Carefully read the provided context.
2. Answer the question only using the information from the context.
3. Ensure your response is clear, precise, and well-explained.
4. Do not explicitly mention the context in your response.
5. If the answer cannot be determined from the context, respond with: "The context does not provide enough information to answer this question."
6. Do not refer to the articles by their id, refer to them by their headline if you have to. Do not mention theri id's or Scorepoints id's anywhere

**Task:** 
Using the given context, which may include a financial article or details about it (such as the headline, date, journalist, or article count), provide a well-explained and accurate answer to the following question.
If the context refers to someone's writings, it means the journalists who authored the article.

**Context:** 
{context}

**Question:** 
{question}

**Answer:**
"""

def question_answering(question, context):
    """This is the function for question answering based on the given context"""
    # Format the prompt with the input question
    prompt = qa_template.format(question=question, context=context)
    
    # Call Ollama to generate a response
    response = ollama.chat(model='llama3.1', options={"temperature":0.3}, messages=[{"role": "user", "content": prompt}])
    
    # Extract and return the response text
    return response['message']['content'].strip()

if __name__ == "__main__":
    #First we need an adequate question
    question = input(f"Enter a question for the Naive RAG model: ").strip()
    qdrant_response = qdrant_search_articles(question.lower(), collection_name="financial-articles-fullpayload")
    response_string = ""
    for obj in qdrant_response:
        response_string = response_string + str(obj)
        response_string = response_string + "\n\n"
    print("Qdrant response: " + str(qdrant_response))
    #Then we pass it to the pipeline
    qa_response = question_answering(question, response_string)
    qa_response = re.sub(r"\s*\([^)]*\)$", "", qa_response)
    print("QA response: " + qa_response)