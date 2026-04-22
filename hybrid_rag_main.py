from question_classification import get_question_classification, classification_with_bert
from cypher_rag import process_question
import ollama
from qdrant_search import qdrant_search_articles, qdrant_search_articles_with_filter
from question_separation import generate_structured_question
import re
from question_cypher_vectorization import add_question_cypher_pair_to_db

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

qa_template_cypher = """
You are an advanced AI assistant that answers questions based on a provided context. 
Your goal is to provide accurate, concise, and well-structured answers strictly using the given information. Do not include outside knowledge or make assumptions.
You will be given a **question** and a **context** in the form of a JSON object. 
The JSON object **only contains context** that includes the answer, though it may not be explicitly detailed.

### Guidelines:
1. Read the provided context carefully.
2. Answer the question based only on the given context.
3. Do not mention the context explicitly in your answer.
4. Just mention the answer which is given in the JSON context, do not overexplain.

### Input:
**Context:** 
{query}
{context}

**Question:** 
{question}

### Response:
"""

def question_answering(question, context):
    """This is the function for question answering based on the given context"""
    # Format the prompt with the input question
    prompt = qa_template.format(question=question, context=context)
    
    # Call Ollama to generate a response
    response = ollama.chat(model='qwen3:8b', options={"temperature":0.3}, messages=[{"role": "user", "content": prompt}])
    
    # Extract and return the response text
    return response['message']['content'].strip()

def question_answering_with_llama(question, context):
    """This is the function for question answering based on the given context"""
    # Format the prompt with the input question
    prompt = qa_template.format(question=question, context=context)
    
    # Call Ollama to generate a response
    response = ollama.chat(model='llama3.1', options={"temperature":0.3}, messages=[{"role": "user", "content": prompt}])
    
    # Extract and return the response text
    return response['message']['content'].strip()

def question_answering_cypher(question, query, context):
    """This is the function for question answering based on the given context for ONLY cypher queries"""
    # Format the prompt with the input question
    prompt = qa_template_cypher.format(question=question, context=context, query=query)
    
    # Call Ollama to generate a response
    response = ollama.chat(model='llama3.1', options={"temperature":0.3}, messages=[{"role": "user", "content": prompt}])
    
    # Extract and return the response text
    return response['message']['content'].strip()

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

    # Find the index of the line containing '</think>'
    start_index = next((i for i, line in enumerate(lines) if '</think>' in line), -1)
    
    # If '</think>' is found, take everything after it
    if start_index != -1:
        lines = lines[start_index + 1:]
    
    # Define the prefixes we are looking for
    prefixes = ("author:", "date:", "headline:", "publisher:", "likes:", "dislikes:", "shares:")
    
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

def save_question_cypher_pair(question, cypher):
    input_question = "Do you find the provided answer satisfactory?"
    
    while True:
        user_input = input(f"{input_question} (y/n): ").strip().lower()
        if user_input in ['y', 'n']:
            break
        else:
            print("Invalid input. Please enter 'y' for yes or 'n' for no.")
    
    # Call the function with the question and the user's answer
    if(user_input == "y"):
        add_question_cypher_pair_to_db(question, cypher)

def hybrid_rag_pipeline(question):
    #First we need to classify the question
    classification = classification_with_bert(question)
    print("Classification: " + classification)
    cypher_query = ""
    if classification == "Metadata-Only Questions":
        #The question is a metadata only question, so we use cypher query
        cypher_query, cypher_response = process_question(question)
        print("Cypher query: " + cypher_query)
        print("Cypher response: " + str(cypher_response))
        qa_response = question_answering_cypher(question, cypher_query, cypher_response)
    
    elif classification == "Content-Only Questions":
        #The question is a content-only question, so we use vector search
        qdrant_response = qdrant_search_articles(question.lower())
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
            #The metadata extractor didn't find any metadata constraints; Use normal vector search
            qdrant_response = qdrant_search_articles(question.lower())
            print("Qdrant response: " + str(qdrant_response))
            qa_response = question_answering(question, qdrant_response)
        else:
            #We use the structured_question to get the cypher response
            cypher_query, cypher_response = process_question(structured_question)
            print("Cypher response: " + str(cypher_response))
            if(len(cypher_response) == 0):
                #The cypher response retured an empty list; Use normal vector search
                qdrant_response = qdrant_search_articles(question.lower())
                print("Qdrant response: " + str(qdrant_response))
                qa_response = question_answering_with_llama(question, qdrant_response)
            else:
                #We need to save the headlines to a list
                headlines = []
                for article in cypher_response:
                    # If 'Headline' is not already a key, rename the first non-'Headline' property to 'Headline'
                    if 'Headline' not in article:
                        for key in list(article.keys()):
                            if key != 'Headline':
                                article['Headline'] = article.pop(key)
                                break
                    headline = article['Headline']
                    headlines.append(headline)
                #We pass the headline list as a filter with the question to the vector search
                qdrant_response = qdrant_search_articles_with_filter(question.lower(), headlines)
                print("Qdrant response: " + str(qdrant_response))
                qa_response = question_answering_with_llama(question, qdrant_response)

    else:
        print("There has been an error during question classification.")
        qa_response = "None"

    qa_response = re.sub(r"\s*\([^)]*\)$", "", qa_response)
    
    print("QA response: " + qa_response)

    #If the user asked a metadata-only or a hybrid question, save the question-cypher pair if the answer is satisfactory
    if(len(cypher_query) > 0):
        save_question_cypher_pair(question, cypher_query)
    return qa_response

if __name__ == "__main__":
    #First we need an adequate question
    question = input(f"Enter a question for the Hybrid RAG model: ").strip()
    #Then we pass it to the pipeline
    hybrid_rag_pipeline(question)