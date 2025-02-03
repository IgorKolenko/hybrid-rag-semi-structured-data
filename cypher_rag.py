import os
from langchain.graphs import Neo4jGraph
from langchain.chains import GraphCypherQAChain
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
import re

def setup_neo4j_chain():
    """Sets up the Neo4j graph connection, initializes the LLM, and returns the query processing chain."""

    # Set up Neo4j connection details
    NEO4J_URI = "neo4j+s://59e1fbcc.databases.neo4j.io"  # Update with your Neo4j URI
    NEO4J_USERNAME = "neo4j"  # Update with your Neo4j username
    NEO4J_PASSWORD = "dJh9qh5q5RNpeHh6zJyu7K9vfbBccgwG3Az5s9iSI_c"  # Update with your Neo4j password

    # Define the Cypher generation prompt template
    template = """
    You are an expert Neo4j Developer tasked with translating user questions into Cypher queries to retrieve information from a Neo4j graph database.

    **Instructions:**
    - Use only the node labels, relationship types, and properties provided in the schema below.
    - If the question refers to an "article" or "journal," interpret it as referring to the "Headline" node.
    - If a question includes a timeframe, always use a date range in the query. For example, if the question asks for data from 2006, write the condition as: WHERE d.date >= date('2006-01-01') AND d.date <= date('2006-12-31')
    - Always write date ranges in a WHERE statement
    - If asked about the latest article or the oldest article, always include -[:PUBLISHED_ON]-(d:Date)
    - Ensure the generated query captures relevant information from the graph database without reducing the retrieved data due to variations in user wording.
    - **Only include information referring to** **headline, journalist, or date** in the cypher.
    - Do not return the same column name twice when returning data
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

    **User’s Question**: {question}

    **Generated Cypher Query:**
    """

    # Create the Cypher prompt template
    cypher_prompt = PromptTemplate(template=template, input_variables=["schema", "question"])

    # Initialize the Neo4j graph connection
    graph = Neo4jGraph(
        url=NEO4J_URI,
        username=NEO4J_USERNAME,
        password=NEO4J_PASSWORD,
    )

    # Initialize the local Ollama LLM
    llm = ChatOllama(model="tomasonjo/llama3-text2cypher-demo")  # Replace with your local model name

    # Create the GraphCypherQAChain
    chain = GraphCypherQAChain.from_llm(
        llm=llm,
        graph=graph,
        verbose=True,
        cypher_prompt=cypher_prompt,
        return_intermediate_steps=True,
        allow_dangerous_requests=True,
        top_k=200
    )

    return chain


def edit_cypher(cypher_query: str) -> str:
    """
    Given a multi-line Cypher query, this function:
      1. Checks if the entire query contains the substring 'WHERE d.date'.
         - If it does, removes everything inside the curly braces for '(d:Date { ... })',
           converting those matches to '(d:Date)'.
      2. For every occurrence of name: 'SOMETHING' or title: 'SOMETHING', it lowercases
         whatever is between the apostrophes.
      3. Checks if there's a line like "WHERE h.date >= date('...') AND h.date <= date('...')"
         and replaces any 'h.date' with 'd.date'.
      4. If such a line is found, verifies if "(d:Date)" is present in the final query. If not,
         appends "-[:PUBLISHED_ON]-(d:Date)" to the end of the first line.
      5. Also changes "WHERE h.date" -> "WHERE d.date" in the scenario described above.
      6. If there is a line of the form "MATCH (d:Date { date >= date('YYYY-MM-DD') AND date <= date('YYYY-MM-DD') })",
         it removes the bracketed expression, leaving "MATCH (d:Date)", and inserts a new line below it:
         "WHERE d.date >= date('YYYY-MM-DD') AND d.date <= date('YYYY-MM-DD')".
      7. Removes arrow brackets (i.e., `<` and `>`) from `[:WRITTEN_BY]` and `[:PUBLISHED_ON]` relationships,
         transforming them into simple `-[:WRITTEN_BY]-` or `-[:PUBLISHED_ON]-`.
    """

    # Decide whether to remove `(d:Date { ... })` based on whether "WHERE d.date" is present.
    remove_date = "WHERE d.date" in cypher_query

    # Split the query into individual lines
    lines = cypher_query.splitlines()
    modified_lines = []

    # Regex to find and replace '(d:Date { ... })' with '(d:Date)'
    date_pattern = re.compile(r"\(d:Date\s*\{[^}]*\}\)")

    # Regex to find `name: '...'` and lowercase the content inside the quotes
    name_pattern = re.compile(r"name\s*:\s*'([^']*)'")

    # Regex to detect "MATCH (d:Date { date >= date('...') AND date <= date('...') })"
    match_date_pattern = re.compile(
        r"MATCH\s*\(d:Date\s*\{\s*date\s*>=\s*date\('([^']*)'\)\s*AND\s*date\s*<=\s*date\('([^']*)'\)\s*\}\)"
    )

    # Track if we found a date-range line (e.g., WHERE h.date >= date(...) AND h.date <= date(...))
    found_date_range_line = False

    for line in lines:
        # Check if the line matches the "MATCH (d:Date { date >= date(...) AND date <= date(...) })" pattern.
        match_obj = match_date_pattern.search(line)
        if match_obj:
            # Capture the two date values from the braces
            start_date = match_obj.group(1)
            end_date = match_obj.group(2)

            # Replace the line with MATCH (d:Date)
            modified_lines.append("MATCH (d:Date)")
            # Insert the line immediately below it
            modified_lines.append(
                f"WHERE d.date >= date('{start_date}') AND d.date <= date('{end_date}')"
            )
            # Move on to the next original line
            continue

        new_line = line

        # If there's a line with "WHERE h.date >= date('...') AND h.date <= date('...')",
        # replace "h.date" with "d.date".
        if "WHERE h.date" in new_line and "AND h.date" in new_line:
            found_date_range_line = True
            new_line = new_line.replace("WHERE h.date", "WHERE d.date").replace("AND h.date", "AND d.date")

        # If removing date filter, replace (d:Date { ... }) with (d:Date)
        if remove_date:
            new_line = date_pattern.sub("(d:Date)", new_line)

        # Lowercase content inside quotes for `name: '...'`
        new_line = name_pattern.sub(
            lambda m: f"name: '{m.group(1).lower()}'",
            new_line
        )

        # Remove arrow brackets for `[:WRITTEN_BY]` or `[:PUBLISHED_ON]`
        # turning "<-[:WRITTEN_BY]-" or "-[:WRITTEN_BY]->" into "-[:WRITTEN_BY]-",
        # similarly for :PUBLISHED_ON.
        new_line = (new_line
            .replace("<-[:WRITTEN_BY]-", "-[:WRITTEN_BY]-")
            .replace("-[:WRITTEN_BY]->", "-[:WRITTEN_BY]-")
            .replace("<-[:PUBLISHED_ON]-", "-[:PUBLISHED_ON]-")
            .replace("-[:PUBLISHED_ON]->", "-[:PUBLISHED_ON]-")
        )

        modified_lines.append(new_line)

    # After processing all lines, check if we need to append "-[:PUBLISHED_ON]-(d:Date)".
    joined_query = "\n".join(modified_lines)
    if found_date_range_line and "(d:Date)" not in joined_query:
        # Append "-[:PUBLISHED_ON]-(d:Date)" to the end of the first line
        modified_lines[0] += "-[:PUBLISHED_ON]-(d:Date)"
        joined_query = "\n".join(modified_lines)

    return joined_query

def process_question(question):
    """Processes the user’s question using the GraphCypherQAChain and returns the cleaned query and the query result."""
    chain = setup_neo4j_chain()
    response = chain({"query": question})
    
    
    # The raw generated Cypher query from the LLM (first intermediate step)
    raw_cypher = response["intermediate_steps"][0]
    print("Raw cypher: ", raw_cypher)
    # The "answer" or result that chain returns (second intermediate step)
    chain_answer = response["intermediate_steps"][1]  
    
    #print("Raw Cypher from LLM:\n", raw_cypher)

    # 1. Clean the Cypher (remove any { ... } inside MATCH (d:Date))
    cleaned_cypher = edit_cypher(raw_cypher["query"])
    #print("Cleaned Cypher:\n", cleaned_cypher)
    
    # 2. Run the cleaned Cypher directly using the same graph instance
    #    The `chain.graph` is the `Neo4jGraph` you initialized in setup_neo4j_chain()
    run_result = chain.graph.query(cleaned_cypher)
    #print("Query Execution Result:", run_result)
    
    # Return the cleaned query and the direct query results
    return cleaned_cypher, run_result

if __name__ == "__main__":
    user_question = input("Please enter your question: ")
    query, result = process_question(user_question)
    print("Query: ", query)
    print("Query Result:", result)
