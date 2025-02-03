from question_classification import get_question_classification
from cypher_rag import process_question
import ollama
from qdrant_search import qdrant_search_articles, qdrant_search_articles_with_filter
from question_separation import generate_structured_question, generate_unstructured_question
import re

qa_template = """
You are an AI financial analyst specializing in extracting insights from financial articles. You will be given a dataset containing financial articles with the following structure:

- **Headline**: The title of the journal.
- **Journalist**: The author of the journal.
- **Date**: The publication date.
- **Article**: The content of the journal.

**Task:** 
Given the context of a financial article or information about the article like the headline, date, journalist or article or journalist count, answer the following question concisely and accurately.
If the context mentions someones writtings, it means the journalists that wrote the article.

**Context:** 
{context}

**Question:** 
{question}

**Instructions:**
1. Use only the provided context to answer the question. Do not use external knowledge.
2. If the context does not contain relevant information, respond with: "The provided article does not contain enough information to answer this question."
3. If the question refers to specific data (e.g., date, journalist, or financial figures), ensure your response extracts and presents that data accurately.
4. Provide your answer in a structured format where applicable, including bullet points or short summaries for clarity.
5. Do not mention the context in your answer.

**Answer:**
"""

qa_template_cypher = """
You are an AI specialized in question answering based strictly on the provided context. 
You will be given a **question** and a **context** in the form of a JSON object. 
The JSON object **only contains context** that includes the answer, though it may not be explicitly detailed.

### Guidelines:
1. **Use Only the Provided Context** – Do not incorporate external knowledge.
2. **Maintain Accuracy** – Ensure that the response directly aligns with the given context.
3. **Be Concise** – Provide a direct and clear response.
4. **Acknowledge Uncertainty** – If the context lacks sufficient detail, indicate that the answer is incomplete rather than making assumptions.
5. Do not mention the context in your answer.
6. DO NOT mention the accuracy of the context in your response. Not even as a side note. Only give the answer to the question.

### Input:
**Context:** 
{query}
{context}

**Question:** 
{question}

### Response:
"""

def question_answering(question, context):
    #This is the function for question answering based on the given context
    # Format the prompt with the input question
    prompt = qa_template.format(question=question, context=context)
    
    # Call Ollama to generate a response
    response = ollama.chat(model='solar', options={"temperature":0.3}, messages=[{"role": "user", "content": prompt}])
    
    # Extract and return the response text
    return response['message']['content'].strip()

def question_answering_cypher(question, query, context):
    #This is the function for question answering based on the given context for ONLY cypher queries
    # Format the prompt with the input question
    prompt = qa_template_cypher.format(question=question, context=context, query=query)
    
    # Call Ollama to generate a response
    response = ollama.chat(model='solar', messages=[{"role": "user", "content": prompt}])
    
    # Extract and return the response text
    return response['message']['content'].strip()

import re

def create_cypher_command(text):
    """
    Given a multiline string, return a single string that starts with
    'List all articles with ' and then includes lines that start with
    'author:', 'date:', or 'headline:', separated by commas.
    
    If there is a line that starts with "date:", and it contains a date
    range in the format 'X - Y', rewrite that portion as:
       'date: from X to Y'
    Unless X == Y, in which case only keep one date (i.e. "date: X").
    """
    # Split the text into lines
    lines = text.strip().splitlines()
    
    # Define the prefixes we are looking for
    prefixes = ("author:", "date:", "headline:")
    
    # Filter and transform lines
    extracted_lines = []
    for line in lines:
        line_stripped = line.strip()
        
        # Check if the line starts with any of the desired prefixes
        if line_stripped.startswith(prefixes):
            # Special handling for date lines
            if line_stripped.startswith("date:"):
                # Remove the "date:" part and strip extra whitespace
                date_content = line_stripped[len("date:"):].strip()
                
                # If the date_content has a dash, assume it's "X - Y"
                if " - " in date_content:
                    from_date, to_date = date_content.split("-", 1)
                    from_date = from_date.strip()
                    to_date = to_date.strip()
                    
                    if from_date == to_date:
                        # If both dates are the same, just keep one
                        new_line = f"date: {from_date}"
                    else:
                        # Rewrite in the "from X to Y" format
                        new_line = f"date: from {from_date} to {to_date}"
                    
                    extracted_lines.append(new_line.lower())
                else:
                    # If there's no dash, just keep the line as is
                    extracted_lines.append(line_stripped.lower())
            else:
                # If it's not a date line, just add the line as is
                extracted_lines.append(line_stripped.lower())
    
    # Build the final string
    if extracted_lines:
        return "List all articles with " + ", ".join(extracted_lines)
    else:
        return "List all articles with "



if __name__ == "__main__":
    #First we need an adequate question
    question = "Which articles were written by more than one person?"
    #Then we need to classify the question
    classification = get_question_classification(question)
    print("Classification: " + classification)
    if classification == "Metadata-Only Questions":
        #The question is a metadata only question, so we use cypher query
        cypher_query, cypher_response = process_question(question)
        print("Cypher query: " + cypher_query)
        print("Cypher response: " + str(cypher_response))
        qa_response = question_answering_cypher(question, cypher_query, cypher_response)
    
    elif classification == "Content-Only Questions":
        #The question is a content-only question, so we use vector search
        qdrant_response = qdrant_search_articles(question)
        print("Qdrant response: " + str(qdrant_response))
        qa_response = question_answering(question, qdrant_response)

    elif classification == "Hybrid / Filtered + Content Questions":
        #The question is a hybrid question, so we query with cypher and vector combined
        #First we need to sepparate the questions for the cypher query and for the vector query
        structured_information = generate_structured_question(question)
        print("Structured information", structured_information)
        structured_question = create_cypher_command(structured_information)
        print("Structured Question:", structured_question)
        if(structured_question.strip().endswith("articles with")):
            qdrant_response = qdrant_search_articles(question)
            print("Qdrant response: " + str(qdrant_response))
            qa_response = question_answering(question, qdrant_response)
        else:
            #We use the structured_question to get the cypher response
            cypher_query, cypher_response = process_question(structured_question)
            print("Cypher response: " + str(cypher_response))
            if(len(cypher_response) == 0):
                qdrant_response = qdrant_search_articles(question)
                print("Qdrant response: " + str(qdrant_response))
                qa_response = question_answering(question, qdrant_response)
            else:
                #We need to save the headlines to a list
                headlines = []
                for article in cypher_response:
                    headline = article['Headline']
                    headlines.append(headline)
                #We pass the headline list as a filter with the question to the vector search
                qdrant_response = qdrant_search_articles_with_filter(question, headlines)
                print("Qdrant response: " + str(qdrant_response))
                qa_response = question_answering(question, qdrant_response)

    else:
        print("There has been an error during question classification.")
        qa_response = "None"

    qa_response = re.sub(r"\s*\([^)]*\)$", "", qa_response)
    print("QA response: " + qa_response)