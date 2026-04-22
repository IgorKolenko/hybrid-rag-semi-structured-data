import os
import re
from langchain.graphs import Neo4jGraph
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
import ollama
from question_cypher_vectorization import get_similar_question_cypher
import torch

def escape_braces(text: str) -> str:
    """
    Finds all occurrences of { ... } in the text (where ... is any content
    not containing braces) and replaces them with double braces, i.e. {{ ... }}.
    This is useful for escaping literal braces in Python format strings.
    """
    return re.sub(r'(?<!\{)\{([^{}]+?)\}(?!\})', r'{{\1}}', text)

def setup_neo4j_env():
    """
    Sets up the Neo4j connection details, the local LLM, and the Cypher prompt template.
    Returns the LLM, graph connection, and the prompt template.
    """
    # Neo4j connection details
    NEO4J_URI = "neo4j+s://1ef00602.databases.neo4j.io"
    NEO4J_USERNAME = "1ef00602"  
    NEO4J_PASSWORD = "QqBzgi3Is5zmz14a01Clhi0X9ie5Uhkk7nfiJeULaO0"
    NEO4J_DATABASE = "1ef00602"

    # Define the Cypher generation prompt template with schema instructions and examples.
    template = """
    You are an expert Neo4j Developer tasked with translating user questions into Cypher queries to retrieve information from a Neo4j graph database.

    **Instructions:**
    - Use only the node labels, relationship types, and properties provided in the schema below.
    - If the question refers to an "article" or "journal," interpret it as referring to the "Headline" node.
    - If a question includes a timeframe, always use a date range in the query. For example, if the question asks for data from 2006, write the condition as: WHERE d.date >= date('2006-01-01') AND d.date <= date('2006-12-31')
    - Always write date ranges in a WHERE statement.
    - If asked about the latest article or the oldest article, always include -[:PUBLISHED_ON]-(d:Date)
    - Ensure the generated query captures relevant information from the graph database without reducing the retrieved data due to variations in user wording.
    - **Only include information referring to** **headline, journalist, or date** in the cypher.
    - Do not return the same column name twice when returning data.
    - Do not include any explanations or apologies in your responses. Return only the generated Cypher statement.

    **Schema:**
    {schema}

    **Examples:**

    1. **Natural Language Question:** 
    "What articles did John Wayne write?"
    
    **Generated Cypher Query:**
    MATCH (j:Journalist {{name: 'John Wayne'}})-[:WRITTEN_BY]-(h:Headline)
    RETURN h.title AS Headline

    2. **Natural Language Question:** 
    "Which journalists wrote the article titled 'Economic Growth in 2025'?" 
    
    **Generated Cypher Query:**
    MATCH (h:Headline {{title: 'Economic Growth in 2025'}})-[:WRITTEN_BY]-(j:Journalist)
    RETURN j.name AS Journalist

    3. **Natural Language Question:** 
    "List all articles published on January 20, 2025." 
    
    **Generated Cypher Query:**
    MATCH (d:Date {{date: date('2025-01-20')}})-[:PUBLISHED_ON]-(h:Headline)
    RETURN h.title AS Headline

    4. **Natural Language Question:** 
    "Retrieve all articles published between January 1, 2025, and March 31, 2025."
    
    **Generated Cypher Query:**
    MATCH (d:Date)-[:PUBLISHED_ON]-(h:Headline)
    WHERE d.date >= date('2025-01-01') AND d.date <= date('2025-03-31')
    RETURN h.title AS Headline

    5. **Natural Language Question:** 
    "What is the latest article written by Matt Miller?"
    
    **Generated Cypher Query:**
    MATCH (j:Journalist {{name: 'Matt Miller'}})-[:WRITTEN_BY]-(h:Headline)-[:PUBLISHED_ON]-(d:Date)
    RETURN h.title As Headline
    ORDER BY d.date DESC
    LIMIT 1

    6. **Natural Language Question:** 
    "How many articles were published by Financial Times?"
    
    **Generated Cypher Query:**
    MATCH (h:Headline)-[:PUBLISHED_BY]->(p:Publisher {{name: "Financial Times"}})
    RETURN COUNT(h) AS numberOfArticles

    7. **Natural Language Question:** 
    "What articles were written by John Wayne that have more likes than dislikes?"
    
    **Generated Cypher Query:**
    MATCH (j:Journalist {{name: "John Wayne"}})<-[:WRITTEN_BY]-(h:Headline)
    MATCH (h)-[:HAS_LIKES]->(l:Likes)
    MATCH (h)-[:HAS_DISLIKES]->(d:Dislikes)
    WHERE l.count > d.count
    RETURN h.title AS Article

    8. **Natural Language Question:** 
    "What article published in 2006 by The Economist has the most shares?"
    
    **Generated Cypher Query:**
    MATCH (h:Headline)-[:PUBLISHED_BY]->(p:Publisher {{name: "The Economist"}})
    MATCH (h)-[:PUBLISHED_ON]->(d:Date)
    WHERE d.date >= date('2006-01-01') AND d.date <= date('2006-12-31')
    MATCH (h)-[:HAS_SHARES]->(s:Shares)
    RETURN h.title AS Article, s.count AS Shares
    ORDER BY s.count DESC
    LIMIT 1

    9. **Natural Language Question:** 
    "What articles written by Mary Sue has over 2000 likes?"
    
    **Generated Cypher Query:**
    MATCH (j:Journalist {{name: "Mary Sue"}})<-[:WRITTEN_BY]-(h:Headline)
    MATCH (h)-[:HAS_LIKES]->(l:Likes)
    WHERE l.count > 2000
    RETURN h.title AS Article, l.count AS Likes

    10. **Natural Language Question:** 
    "Which author wrote the lates article published by Forbes?"
    
    **Generated Cypher Query:**
    MATCH (h:Headline)-[:PUBLISHED_BY]->(p:Publisher {{name: "Forbes"}}),
    (h)-[:PUBLISHED_ON]->(d:Date),
    (h)-[:WRITTEN_BY]->(j:Journalist)
    RETURN j.name AS author
    ORDER BY d.date DESC
    LIMIT 1

    11. **Natural Language Question:** 
    "Which publisher released the most-shared article written by John Oliver?"
    
    **Generated Cypher Query:**
    MATCH (h:Headline)-[:WRITTEN_BY]->(j:Journalist {{name:"John Oliver"}}),
    (h)-[:HAS_SHARES]->(s:Shares),
    (h)-[:PUBLISHED_BY]->(p:Publisher)
    RETURN p.name AS publisher
    ORDER BY s.count DESC
    LIMIT 1

    12. **Natural Language Question:** 
    "How many likes does the oldest article written by Antonio Kemp and published by Bloomberg have?"
    
    **Generated Cypher Query:**
    MATCH (h:Headline)-[:WRITTEN_BY]->(j:Journalist {{name:"Antonio Kemp"}}),
    (h)-[:PUBLISHED_BY]->(p:Publisher {{name:"Bloomberg"}}),
    (h)-[:PUBLISHED_ON]->(d:Date),
    (h)-[:HAS_LIKES]->(l:Likes)
    RETURN l.count AS likes
    ORDER BY d.date ASC
    LIMIT 1

    13. **Natural Language Question:** 
    "What is the most disliked article published by Business Insider in 2010?"
    
    **Generated Cypher Query:**
    MATCH (h:Headline)-[:PUBLISHED_BY]->(p:Publisher {{name:"Business Insider"}}),
    (h)-[:PUBLISHED_ON]->(d:Date),
    (h)-[:HAS_DISLIKES]->(di:Dislikes)
    WHERE d.date >= date("2010-01-01") AND d.date < date("2011-01-01")
    RETURN h.title AS article, di.count AS dislikes
    ORDER BY di.count DESC
    LIMIT 1

    14. **Natural Language Question:** 
    "On what date was the oldest Financial Times article with over 3000 shares published?"
    
    **Generated Cypher Query:**
    MATCH (h:Headline)-[:PUBLISHED_BY]->(p:Publisher {{name:"Financial Times"}}),
    (h)-[:PUBLISHED_ON]->(d:Date),
    (h)-[:HAS_SHARES]->(s:Shares)
    WHERE s.count > 3000
    RETURN d.date AS publishedDate
    ORDER BY d.date ASC
    LIMIT 1

    15. **Natural Language Question:** 
    "Who wrote the latest article published by Financial Times which have over 5000 shares?"

    **Generated Cypher Query:**
    MATCH (h:Headline)-[:PUBLISHED_BY]->(p:Publisher {{name: "Financial Times"}})
    MATCH (h)-[:HAS_SHARES]->(s:Shares)
    WHERE s.count > 5000
    MATCH (h)-[:PUBLISHED_ON]->(d:Date)
    MATCH (h)-[:WRITTEN_BY]->(j:Journalist)
    RETURN h.title AS title, j.name AS journalist, d.date AS publish_date, s.count AS shares
    ORDER BY d.date DESC
    LIMIT 1

    **User’s Question**: {question}

    **Generated Cypher Query:**
    """
    # Create the prompt template object.
    cypher_prompt = PromptTemplate(template=template, input_variables=["schema", "question"])

    # Initialize the Neo4j graph connection.
    graph = Neo4jGraph(
        url=NEO4J_URI,
        username=NEO4J_USERNAME,
        password=NEO4J_PASSWORD,
        database=NEO4J_DATABASE,
    )

    # Initialize the local Ollama LLM.
    llm = ChatOllama(model="tomasonjo/llama3-text2cypher-demo:8b_16bit") 

    return llm, graph, cypher_prompt

def edit_cypher(cypher_query: str) -> str:
    """
    Given a multi-line Cypher query, this function:
      1. Checks if the entire query contains the substring 'WHERE d.date'.
         - If it does, removes everything inside the curly braces for '(d:Date { ... })',
           converting those matches to '(d:Date)'.
      2. For every occurrence of name: 'SOMETHING' or name: "SOMETHING", it lowercases the content inside the quotes.
         Additionally, it lowercases everything inside the quotes after title: as well.
         - If the content inside the quotes is additionally wrapped in single quotes (e.g., "'SOMETHING'"),
           those extra single quotes are removed.
      3. Checks if there's a line like "WHERE h.date >= date('...') AND h.date <= date('...')"
         and replaces any 'h.date' with 'd.date'.
      4. If such a line is found, verifies if "(d:Date)" is present in the final query. If not,
         appends "-[:PUBLISHED_ON]-(d:Date)" to the end of the first line.
      5. Also changes "WHERE h.date" -> "WHERE d.date" in the scenario described above.
      6. If there is a line of the form "MATCH (d:Date { date >= date('YYYY-MM-DD') AND date <= date('YYYY-MM-DD') })",
         it removes the bracketed expression, leaving "MATCH (d:Date)", and inserts a new line below it:
         "WHERE d.date >= date('YYYY-MM-DD') AND d.date <= date('YYYY-MM-DD')".
      7. Removes arrow brackets (i.e., `<` and `>`) from relationships like [:WRITTEN_BY] and [:PUBLISHED_ON],
         transforming them into simple `-[:WRITTEN_BY]-` or `-[:PUBLISHED_ON]-`.
    """
    remove_date = "WHERE d.date" in cypher_query
    lines = cypher_query.splitlines()
    modified_lines = []

    date_pattern = re.compile(r"\(d:Date\s*\{[^}]*\}\)")
    # Patterns for name and title, capturing the quote type and content.
    name_pattern = re.compile(r"name\s*:\s*(['\"])([^'\"]*?)\1")
    title_pattern = re.compile(r"title\s*:\s*(['\"])([^'\"]*?)\1")
    match_date_pattern = re.compile(
        r"MATCH\s*\(d:Date\s*\{\s*date\s*>=\s*date\('([^']*)'\)\s*AND\s*date\s*<=\s*date\('([^']*)'\)\s*\}\)"
    )

    found_date_range_line = False

    # Helper function to process captured content for name/title
    def process_content(m):
        quote = m.group(1)
        content = m.group(2)
        # Remove extra encapsulating single quotes if present
        if content.startswith("'") and content.endswith("'") and len(content) > 1:
            content = content[1:-1]
        return f"{m.string[m.start():m.start()]}".split(":")[0] + f": {quote}{content.lower()}{quote}"

    # Updated lambda functions to process name and title accordingly.
    def replace_name(m):
        quote = m.group(1)
        content = m.group(2)
        if content.startswith("'") and content.endswith("'") and len(content) > 1:
            content = content[1:-1]
        return f"name: {quote}{content.lower()}{quote}"
    
    def replace_title(m):
        quote = m.group(1)
        content = m.group(2)
        if content.startswith("'") and content.endswith("'") and len(content) > 1:
            content = content[1:-1]
        return f"title: {quote}{content.lower()}{quote}"
    
    for line in lines:
        # Handle the MATCH (d:Date { ... }) pattern with dates
        match_obj = match_date_pattern.search(line)
        if match_obj:
            start_date = match_obj.group(1)
            end_date = match_obj.group(2)
            modified_lines.append("MATCH (d:Date)")
            modified_lines.append(f"WHERE d.date >= date('{start_date}') AND d.date <= date('{end_date}')")
            continue

        new_line = line

        # Replace h.date with d.date for date range lines
        if "WHERE h.date" in new_line and "AND h.date" in new_line:
            found_date_range_line = True
            new_line = new_line.replace("WHERE h.date", "WHERE d.date").replace("AND h.date", "AND d.date")

        # If query contains WHERE d.date, remove inner contents of (d:Date { ... })
        if remove_date:
            new_line = date_pattern.sub("(d:Date)", new_line)
        
        # Process name and title patterns with the updated lambdas
        new_line = name_pattern.sub(replace_name, new_line)
        new_line = title_pattern.sub(replace_title, new_line)
        
        # Remove arrow brackets from relationship patterns
        new_line = (new_line
            .replace("<-[:WRITTEN_BY]-", "-[:WRITTEN_BY]-")
            .replace("-[:WRITTEN_BY]->", "-[:WRITTEN_BY]-")
            .replace("<-[:PUBLISHED_ON]-", "-[:PUBLISHED_ON]-")
            .replace("-[:PUBLISHED_ON]->", "-[:PUBLISHED_ON]-")
            .replace("<-[:HAS_LIKES]-", "-[:HAS_LIKES]-")
            .replace("-[:HAS_LIKES]->", "-[:HAS_LIKES]-")
            .replace("<-[:HAS_DISLIKES]-", "-[:HAS_DISLIKES]-")
            .replace("-[:HAS_DISLIKES]->", "-[:HAS_DISLIKES]-")
            .replace("<-[:HAS_SHARES]-", "-[:HAS_SHARES]-")
            .replace("-[:HAS_SHARES]->", "-[:HAS_SHARES]-")
        )
        modified_lines.append(new_line)

    joined_query = "\n".join(modified_lines)
    if found_date_range_line and "(d:Date)" not in joined_query:
        modified_lines[0] += "-[:PUBLISHED_ON]-(d:Date)"
        joined_query = "\n".join(modified_lines)

    return joined_query

def generate_cypher(question: str, schema: str, prompt_template: PromptTemplate, llm: ChatOllama) -> str:
    """
    Generates a Cypher query using the provided LLM and prompt template.
    """
    prompt_text = prompt_template.format(schema=schema, question=question)
    # Generate the raw Cypher query using the LLM.
    raw_cypher = ollama.chat(model='tomasonjo/llama3-text2cypher-demo:8b_16bit', messages=[{"role": "user", "content": prompt_text}])
    return raw_cypher['message']['content'].strip()

def rewrite_cypher_on_error(error_message: str, original_query: str, question: str, schema: str, prompt_template: PromptTemplate, llm: ChatOllama) -> str:
    """
    Given an error message and the original query, this function prompts the LLM to
    revise the Cypher query to correct the error.
    """
    template = """
    You are an expert Neo4j Developer tasked with translating user questions into Cypher queries to retrieve information from a Neo4j graph database.

    **Instructions:**
    - Use only the node labels, relationship types, and properties provided in the schema below.
    - If the question refers to an "article" or "journal," interpret it as referring to the "Headline" node.
    - If a question includes a timeframe, always use a date range in the query. For example, if the question asks for data from 2006, write the condition as: WHERE d.date >= date('2006-01-01') AND d.date <= date('2006-12-31')
    - Always write date ranges in a WHERE statement.
    - If asked about the latest article or the oldest article, always include -[:PUBLISHED_ON]-(d:Date)
    - Ensure the generated query captures relevant information from the graph database without reducing the retrieved data due to variations in user wording.
    - **Only include information referring to** **headline, journalist, or date** in the cypher.
    - Do not return the same column name twice when returning data.
    - Do not include any explanations or apologies in your responses. Return only the generated Cypher statement.

    **Schema:**
    {schema}

    **Examples:**

    1. **Natural Language Question:** 
    "What articles did John Wayne write?"
    
    **Generated Cypher Query:**
    MATCH (j:Journalist {{name: 'John Wayne'}})-[:WRITTEN_BY]-(h:Headline)
    RETURN h.title AS Headline

    2. **Natural Language Question:** 
    "Which journalists wrote the article titled 'Economic Growth in 2025'?" 
    
    **Generated Cypher Query:**
    MATCH (h:Headline {{title: 'Economic Growth in 2025'}})-[:WRITTEN_BY]-(j:Journalist)
    RETURN j.name AS Journalist

    3. **Natural Language Question:** 
    "List all articles published on January 20, 2025." 
    
    **Generated Cypher Query:**
    MATCH (d:Date {{date: date('2025-01-20')}})-[:PUBLISHED_ON]-(h:Headline)
    RETURN h.title AS Headline

    4. **Natural Language Question:** 
    "Retrieve all articles published between January 1, 2025, and March 31, 2025."
    
    **Generated Cypher Query:**
    MATCH (d:Date)-[:PUBLISHED_ON]-(h:Headline)
    WHERE d.date >= date('2025-01-01') AND d.date <= date('2025-03-31')
    RETURN h.title AS Headline

    5. **Natural Language Question:** 
    "What is the latest article written by Matt Miller?"
    
    **Generated Cypher Query:**
    MATCH (j:Journalist {{name: 'Matt Miller'}})-[:WRITTEN_BY]-(h:Headline)-[:PUBLISHED_ON]-(d:Date)
    RETURN h.title As Headline
    ORDER BY d.date DESC
    LIMIT 1

    6. **Natural Language Question:** 
    "How many articles were published by Financial Times?"
    
    **Generated Cypher Query:**
    MATCH (h:Headline)-[:PUBLISHED_BY]->(p:Publisher {{name: "Financial Times"}})
    RETURN COUNT(h) AS numberOfArticles

    7. **Natural Language Question:** 
    "What articles were written by John Wayne that have more likes than dislikes?"
    
    **Generated Cypher Query:**
    MATCH (j:Journalist {{name: "John Wayne"}})<-[:WRITTEN_BY]-(h:Headline)
    MATCH (h)-[:HAS_LIKES]->(l:Likes)
    MATCH (h)-[:HAS_DISLIKES]->(d:Dislikes)
    WHERE l.count > d.count
    RETURN h.title AS Article

    8. **Natural Language Question:** 
    "What article published in 2006 by The Economist has the most shares?"
    
    **Generated Cypher Query:**
    MATCH (h:Headline)-[:PUBLISHED_BY]->(p:Publisher {{name: "The Economist"}})
    MATCH (h)-[:PUBLISHED_ON]->(d:Date)
    WHERE d.date >= date('2006-01-01') AND d.date <= date('2006-12-31')
    MATCH (h)-[:HAS_SHARES]->(s:Shares)
    RETURN h.title AS Article, s.count AS Shares
    ORDER BY s.count DESC
    LIMIT 1

    9. **Natural Language Question:** 
    "What articles written by Mary Sue has over 2000 likes?"
    
    **Generated Cypher Query:**
    MATCH (j:Journalist {{name: "Mary Sue"}})<-[:WRITTEN_BY]-(h:Headline)
    MATCH (h)-[:HAS_LIKES]->(l:Likes)
    WHERE l.count > 2000
    RETURN h.title AS Article, l.count AS Likes

    10. **Natural Language Question:** 
    "Which author wrote the lates article published by Forbes?"
    
    **Generated Cypher Query:**
    MATCH (h:Headline)-[:PUBLISHED_BY]->(p:Publisher {{name: "Forbes"}}),
    (h)-[:PUBLISHED_ON]->(d:Date),
    (h)-[:WRITTEN_BY]->(j:Journalist)
    RETURN j.name AS author
    ORDER BY d.date DESC
    LIMIT 1

    11. **Natural Language Question:** 
    "Which publisher released the most-shared article written by John Oliver?"
    
    **Generated Cypher Query:**
    MATCH (h:Headline)-[:WRITTEN_BY]->(j:Journalist {{name:"John Oliver"}}),
    (h)-[:HAS_SHARES]->(s:Shares),
    (h)-[:PUBLISHED_BY]->(p:Publisher)
    RETURN p.name AS publisher
    ORDER BY s.count DESC
    LIMIT 1

    12. **Natural Language Question:** 
    "How many likes does the oldest article written by Antonio Kemp and published by Bloomberg have?"
    
    **Generated Cypher Query:**
    MATCH (h:Headline)-[:WRITTEN_BY]->(j:Journalist {{name:"Antonio Kemp"}}),
    (h)-[:PUBLISHED_BY]->(p:Publisher {{name:"Bloomberg"}}),
    (h)-[:PUBLISHED_ON]->(d:Date),
    (h)-[:HAS_LIKES]->(l:Likes)
    RETURN l.count AS likes
    ORDER BY d.date ASC
    LIMIT 1

    13. **Natural Language Question:** 
    "What is the most disliked article published by Business Insider in 2010?"
    
    **Generated Cypher Query:**
    MATCH (h:Headline)-[:PUBLISHED_BY]->(p:Publisher {{name:"Business Insider"}}),
    (h)-[:PUBLISHED_ON]->(d:Date),
    (h)-[:HAS_DISLIKES]->(di:Dislikes)
    WHERE d.date >= date("2010-01-01") AND d.date < date("2011-01-01")
    RETURN h.title AS article, di.count AS dislikes
    ORDER BY di.count DESC
    LIMIT 1

    14. **Natural Language Question:** 
    "On what date was the oldest Financial Times article with over 3000 shares published?"
    
    **Generated Cypher Query:**
    MATCH (h:Headline)-[:PUBLISHED_BY]->(p:Publisher {{name:"Financial Times"}}),
    (h)-[:PUBLISHED_ON]->(d:Date),
    (h)-[:HAS_SHARES]->(s:Shares)
    WHERE s.count > 3000
    RETURN d.date AS publishedDate
    ORDER BY d.date ASC
    LIMIT 1

    15. **Natural Language Question:** 
    "Who wrote the latest article published by Financial Times which have over 5000 shares?"

    **Generated Cypher Query:**
    MATCH (h:Headline)-[:PUBLISHED_BY]->(p:Publisher {{name: "Financial Times"}})
    MATCH (h)-[:HAS_SHARES]->(s:Shares)
    WHERE s.count > 5000
    MATCH (h)-[:PUBLISHED_ON]->(d:Date)
    MATCH (h)-[:WRITTEN_BY]->(j:Journalist)
    RETURN h.title AS title, j.name AS journalist, d.date AS publish_date, s.count AS shares
    ORDER BY d.date DESC
    LIMIT 1

    **User’s Question**: {question}

    Your previously generated Cypher query: {original_query}
    resulted in the following error when executed: {error_message}
    Please revise the Cypher query to correct the error. Return **only** the corrected cypher.

    **Generated Cypher Query:**
    """

    cypher_prompt = PromptTemplate(template=template, input_variables=["schema", "question", "original_query", "error_message"])
    prompt_text = prompt_template.format(schema=schema, question=question, original_query=original_query, error_message=error_message)

    new_raw_cypher = ollama.chat(model='tomasonjo/llama3-text2cypher-demo:8b_16bit', messages=[{"role": "user", "content": prompt_text}])
    return new_raw_cypher['message']['content'].strip()

def process_question(question: str):
    """
    Processes the user's question by:
      1. Generating a Cypher query using the LLM and prompt template.
      2. Cleaning the generated query.
      3. Executing the cleaned query on the Neo4j graph.
    If the query execution fails, it attempts to have the LLM rewrite the query based on the error.
    The process is repeated up to 5 times before failing.
    Returns the cleaned query and the query results.
    """
    # Setup the environment: LLM, Neo4j graph, and prompt.
    llm, graph, cypher_prompt = setup_neo4j_env()

    # Define the schema details (adjust as needed for your graph)
    schema_text = """
    Nodes:
        - Headline
            Properties:
                - title (String)
        - Likes
            Properties:
                - count (Number)
        - Dislikes
            Properties:
                - count (Number)
        - Shares
            Properties:
                - count (Number)
        - Date
            Properties:
                - date (Date)
        - Journalist
            Properties:
                - name (String)
        - Publisher
            Properties:
                - name (String)

    Relationships:
        - (Headline)-[:HAS_LIKES]->(Likes)
        - (Headline)-[:HAS_DISLIKES]->(Dislikes)
        - (Headline)-[:HAS_SHARES]->(Shares)
        - (Headline)-[:PUBLISHED_ON]->(Date)
        - (Headline)-[:WRITTEN_BY]->(Journalist)
        - (Headline)-[:PUBLISHED_BY]->(Publisher)
    """

    # Optionally use a similar question-cypher pair to improve query generation.
    similar_pair = get_similar_question_cypher(question)
    if similar_pair is not None:
        print("Adding similar question - cypher pair to template: ", similar_pair)
        # Escape any single braces in the cypher example so that they become double braces.
        escaped_cypher = escape_braces(similar_pair['cypher'])
        subtemplate = (
            "\nUse this example question - cypher pair to help generate a new cypher for the question that will be provided:\n\n"
            f"Question: {similar_pair['question']}\nCypher: {escaped_cypher}\n"
        )
        original_template = cypher_prompt.template
        new_template = original_template.replace("**User’s Question**:", f"{subtemplate}\n**User’s Question**:")
        cypher_prompt = PromptTemplate(template=new_template, input_variables=["schema", "question"])

    # Generate the raw Cypher query from the LLM.
    raw_cypher = generate_cypher(question, schema_text, cypher_prompt, llm)
    print("Raw Cypher:", raw_cypher)

    # Clean the generated Cypher query.
    cleaned_cypher = edit_cypher(raw_cypher)
    print("Cleaned Cypher:", cleaned_cypher)

    # Try to execute the query. If it fails, attempt to have the LLM rewrite it, up to 5 times.
    attempts = 0
    max_attempts = 5
    while attempts < max_attempts:
        try:
            run_result = graph.query(cleaned_cypher)
            break  # Query executed successfully.
        except Exception as e:
            print("Error encountered during query execution:", e)
            attempts += 1
            if attempts >= max_attempts:
                raise Exception(f"Query failed after {max_attempts} attempts") from e
            # Rewrite the query using the LLM based on the error message.
            new_raw_cypher = rewrite_cypher_on_error(str(e), cleaned_cypher, question, schema_text, cypher_prompt, llm)
            print("Rewritten Raw Cypher:", new_raw_cypher)
            cleaned_cypher = edit_cypher(new_raw_cypher)
            print("Rewritten Cleaned Cypher:", cleaned_cypher)

    torch.cuda.empty_cache()
    return cleaned_cypher, run_result

if __name__ == "__main__":
    user_question = input("Please enter your question: ")
    query, result = process_question(user_question)
    print("Query:", query)
    print("Query Result:", result)
