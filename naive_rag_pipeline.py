from question_classification import classification_with_bert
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

def question_answering(question, context, model):
    """This is the function for question answering based on the given context"""
    # Format the prompt with the input question
    prompt = qa_template.format(question=question, context=context)
    
    # Call Ollama to generate a response
    response = ollama.chat(model=model, options={"temperature":0.3}, messages=[{"role": "user", "content": prompt}])
    
    # Extract and return the response text
    return response['message']['content'].strip()

def naive_rag_pipeline(question):
    #First we need to classify the question
    classification = classification_with_bert(question)
    print("Classification: " + classification)
    if classification == "Metadata-Only Questions":
        #If the question is a Metadata-Only Question we use the financial-articles-no-content qdrant collection with the llama3.1 model for question answering
        qdrant_response = qdrant_search_articles(question.lower(), collection_name="financial-articles-no-content")
        response_string = ""
        for obj in qdrant_response:
            response_string = response_string + str(obj)
            response_string = response_string + "\n\n"
        print("Qdrant response: " + str(qdrant_response))
        #Then we pass it to the pipeline
        qa_response = question_answering(question, response_string, "llama3.1")
        qa_response = re.sub(r"\s*\([^)]*\)$", "", qa_response)

    elif classification == "Content-Only Questions":
        #If the question is a Content-Only Question we use the financial-articles qdrant collection with the qwen3:8b model for question answering
        qdrant_response = qdrant_search_articles(question.lower(), collection_name="financial-articles")
        response_string = ""
        for obj in qdrant_response:
            response_string = response_string + str(obj)
            response_string = response_string + "\n\n"
        print("Qdrant response: " + str(qdrant_response))
        #Then we pass it to the pipeline
        qa_response = question_answering(question, response_string, "qwen3:8b")
        qa_response = re.sub(r"\s*\([^)]*\)$", "", qa_response)

    elif classification == "Hybrid / Filtered + Content Questions":
        #If the question is a Hybrid / Filtered + Content Question we use the financial-articles-fullpayload qdrant collection with the llama3.1 model for question answering
        qdrant_response = qdrant_search_articles(question.lower(), collection_name="financial-articles-fullpayload")
        response_string = ""
        for obj in qdrant_response:
            response_string = response_string + str(obj)
            response_string = response_string + "\n\n"
        print("Qdrant response: " + str(qdrant_response))
        #Then we pass it to the pipeline
        qa_response = question_answering(question, response_string, "llama3.1")
        qa_response = re.sub(r"\s*\([^)]*\)$", "", qa_response)
        
    else:
        raise ValueError(f"Unknown classification: {classification}")
    print("QA response: " + qa_response)

if __name__ == "__main__":
    question = input("Enter a question for the Naive RAG model: ").strip()
    naive_rag_pipeline(question)
