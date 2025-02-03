import sys
from yachalk import chalk
sys.path.append("..")

import json
import ollama.client as client
import re
import json
import nltk

def extractConcepts(prompt: str, metadata={}, model="mistral-openorca:latest"):
    SYS_PROMPT = (
        "Your task is extract the key concepts (and non personal entities) mentioned in the given context. "
        "Extract only the most important and atomistic concepts, if  needed break the concepts down to the simpler concepts."
        "Categorize the concepts in one of the following categories: "
        "[event, concept, place, object, document, organisation, condition, misc]\n"
        "Format your output as a list of json with the following format:\n"
        "[\n"
        "   {\n"
        '       "entity": The Concept,\n'
        '       "importance": The concontextual importance of the concept on a scale of 1 to 5 (5 being the highest),\n'
        '       "category": The Type of Concept,\n'
        "   }, \n"
        "{ }, \n"
        "]\n"
    )
    response, _ = client.generate(model_name=model, system=SYS_PROMPT, prompt=prompt)
    try:
        result = json.loads(response)
        result = [dict(item, **metadata) for item in result]
    except:
        print("\n\nERROR ### Here is the buggy response: ", response, "\n\n")
        result = None
    return result


def graphPrompt(input: str, metadata={}, model="mistral-openorca:latest"):
    if model == None:
        model = "mistral-openorca:latest"

    # Ensure the NLTK sentence tokenizer is available
    nltk.download('punkt', quiet=True)

    # Download the 'punkt_tab' resource
    nltk.download('punkt_tab')

    # Split the input text into sentences
    sentences = nltk.sent_tokenize(input)

    SYS_PROMPT = (
        "You are a network graph maker who extracts terms and their relationships from a given context. "
        "You are provided with a context chunk (delimited by ```). Your task is to extract the ontology "
        "of terms mentioned in the given context. These terms should represent the key concepts as per the context.\n\n"
        "Labels Definitions:\n"
        "- **Person**: Person name without any adjectives. Remember, a person may be referenced by their name or using a pronoun.\n"
        "- **Object**: Do not add the definite article 'the' in the object name.\n"
        "- **Event**: Event involving multiple people. Do not include qualifiers or verbs like gives, leaves, works, etc.\n"
        "- **Place**: Identify the name of a specific location, without descriptors like 'near,' 'in,' or 'at.' This can be a geographic region, building, or specific site.\n"
        "- **Document**: The title of a single written or digital document. Avoid using phrases like 'a copy of' or 'the text.' The name should be presented in its simplest form.\n"
        "- **Organisation**: The official name of a group, company, institution, or agency. Do not include any descriptors or qualifiers (like 'large,' 'important') or the article 'the.'\n"
        "- **Action**: The verb or phrase indicating an act or process, like 'run' or 'purchase.' Keep it simple, without additional modifiers like 'quickly' or 'efficiently.'\n"
        "- **Condition**: A state, status, or circumstance, usually describing a person, object, or concept. Avoid any modifiers and stick to terms like 'health,' 'status,' or 'condition.'\n"
        "- **Acronym**: An abbreviation of a longer name or term, formed by the initial letters of each word, like 'NASA.' Provide the acronym only, without expanding it.\n"
        "- **Service**: The name of a professional or institutional service provided, like 'transport' or 'customer support.' Avoid specifying the nature or quality of the service.\n"
        "- **Concept**: An abstract idea or notion, like 'freedom' or 'justice.' Do not add modifiers, explanations, or qualifiers.\n"
        "- **Date**: A specific point in time, like 'January 1, 2023,' or a broader time period, like '20th century.' Dates should be extracted without surrounding context or descriptors.\n"
        "- **Number**: Any numerical value, whether it represents a quantity, measurement, or other abstract figure. Avoid adding units or qualifiers unless they are inseparable from the number (e.g., '3.14').\n"
        "- **Miscellaneous**: Any important concept that cannot be categorized with any other given label.\n\n"
        "Relationships Definition:\n"
        "A connection or association between two entities, indicating how they interact, are linked, or influence each other. "
        "This can represent roles (e.g., 'works for'), dependencies (e.g., 'requires'), origins (e.g., 'comes from'), ownership "
        "(e.g., 'possesses'), or other meaningful associations. Specify the nature of the relationship clearly without adding context "
        "or interpretation beyond the connection itself. Do not reference the nodes in the relationships.\n\n"
        "**Important Guidelines:**\n"
        "- Entities (nodes) **should not contain verbs**; they should only include **nouns and adjectives** related to the entity.\n"
        "- Nouns that represent relationships to other entities should be included only in the relationships (edges), not in the entities themselves.\n"
        "- **Node Assignment:** In each relationship, **node_1** should always be the **subject** (the entity performing the action or being in a certain state), and **node_2** should always be the **object** (the entity that the action is directed towards or related to).\n"
        "- For example, in the sentence 'Mary works for Google', **node_1** is 'Mary', and **node_2** is 'Google'.\n\n"
        "Thought 1: While traversing through each sentence, think about the key terms mentioned in it.\n"
        "\t- Terms may include Person, Object, Event, Place, Document, Organisation, Action, Condition, Acronym, Service, Concept, Date, Number, Miscellaneous.\n"
        "\t- Terms should be as atomistic as possible.\n"
        "\t- Ensure that terms (entities) consist only of nouns and adjectives relevant to the entity, **without any verbs**.\n\n"
        "Thought 2: Think about how these terms can have one-on-one relations with other terms.\n"
        "\t- Terms that are mentioned in the same sentence are typically related to each other.\n"
        "\t- Assign **node_1** and **node_2** according to the subject and object roles.\n"
        "\t- Terms can be related to many other terms.\n\n"
        "Thought 3: Find out the relation between each such related pair of terms.\n"
        "\t- Use the relationships definition to specify the nature of the relationship.\n"
        "\t- Ensure the relationship is concise and does not reference the nodes.\n"
        "\t- Relationships should capture the connection using verbs or relational nouns, without including the names of the entities.\n\n"
        "Format your output as a list of JSON objects. Each element of the list contains a pair of terms, their labels, "
        "and the relationship between them, like the following:\n"
        "[\n"
        "   {\n"
        '       "node_1": "A concept from the extracted ontology",\n'
        '       "node_1_label": "Label of node_1 (e.g., Person, Object, Place, etc.)",\n'
        '       "node_2": "A related concept from the extracted ontology",\n'
        '       "node_2_label": "Label of node_2 (e.g., Person, Object, Place, etc.)",\n'
        '       "edge": "Relationship between node_1 and node_2 in a single expression. Examples of relationships could be: '
        '\'is sibling of\', \'works with\', \'is married to\', \'is subsidiary of\', \'collaborated with\', \'founded by\', etc."\n'
        "   },\n"
        "   {...}\n"
        "]"
    )

    all_results = []

    for sentence in sentences:
        USER_PROMPT = f"context: ```{sentence}``` \n\n output: "
        response, _ = client.generate(model_name=model, system=SYS_PROMPT, prompt=USER_PROMPT)
        try:
            result = json.loads(response)

            # Ensure all values in the JSON are strings
            for item in result:
                for key in item:
                    item[key] = str(item[key])

            # Add metadata to each item
            result = [dict(item, **metadata) for item in result]

            # Append to all_results
            all_results.extend(result)
        except json.JSONDecodeError:
            print("\n\nERROR ### Here is the buggy response: ", response, "\n\n")
            continue  # Skip this sentence and continue to the next

    # Post-processing: Ensure node_1 is the subject and node_2 is the object
    corrected_result = []

    for item in all_results:
        node_1 = item.get('node_1', '').strip()
        node_2 = item.get('node_2', '').strip()

        # Use simple heuristic: Check if node_2 appears before node_1 in the input text
        node_1_in_text = node_1.lower() in input.lower()
        node_2_in_text = node_2.lower() in input.lower()

        node_1_index = input.lower().find(node_1.lower()) if node_1_in_text else -1
        node_2_index = input.lower().find(node_2.lower()) if node_2_in_text else -1

        # If node_2 appears before node_1, swap them
        if node_2_index != -1 and node_1_index != -1 and node_2_index < node_1_index:
            # Swap the nodes and their labels
            item['node_1'], item['node_2'] = item['node_2'], item['node_1']
            item['node_1_label'], item['node_2_label'] = item['node_2_label'], item['node_1_label']
            # Optionally, adjust the edge if needed
        corrected_result.append(item)

    return corrected_result



