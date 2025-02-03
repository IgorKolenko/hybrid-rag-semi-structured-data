import ollama

test_template = """
You will be given a question related to a journal, a set of journals, or their authors. 

### **Your Task**:
Extract and format only the relevant information based on the question. Follow these strict guidelines:

---

### **Guidelines**:
- **Only extract questions referring to**:  
  - **headline** (exact title of an article)  
  - **journalist** (author of the article)  
  - **date** (publication date or date range)  

- **Ignore** any mention of:  
  - article themes  
  - headline meaning  
  - content details  
  - anything within the article text itself  

- **Do not include**:
  - definitions of articles or headlines  
  - any explanations about what an article or headline represents  

- **If a question contains only unstructured data (without a clear request for headline, journalist, or date), return**:  "no question found"

- **Return only the extracted information** without any additional explanation.  

- **Do not return any extra formatting or placeholders** (such as square brackets `[ ]`)

### **Formatting Rules**:
- **If the question references an author's name**, return:  author: Author's Name
- **If the question references a date or date range or latest or oldest date**, return:  date: Start Date - End Date or date: latest or date: oldest
- **If the question references a specific article headline**, return:  headline: Headline Name

Examples:
1. Question: "What are the main themes in journals published in 1993 by John Wayne?"
   Output:
   author: John Wayne
   date: 1.1.1993 - 31.12.1993

2. Question: "How many articles discuss economic crises from 1990 to 2000?
   Output:
   date: 1.1.1990 - 1.1.2000

3. Question: "What are the key insights from the headlines of articles published in 2015?"
   Output:
   date: 1.1.2015 - 31.12.2015

4. Question: "What themes does the author Mark Williams cover in his article 'Profit margins of Coca Cola'?
   Output:
   author: Mark Williams
   headline: Profit margins of Coca Cola

5. Question: "What is the concencus of bitcoin incluence on the financial state of Europe in the articles written by Luis Doe?"
   Output:
   author: Luis Doe

6. Question: "How much does Sony expect its profits to increase written in the latest article by John Doe?
   Output:
   author: John Doe
   date: latest

7. Question: "How did Apples third-quarter performance compare with Samsungs results in the oldest article written by Will Bill?"
   Output:
   author: Will Bill
   date: oldest

**Complex Question:** {question}

**Extracted Question:**
"""

# Define the template
structured_questions_template = """
You are a question simplifier that extracts a structured query from a more complex question.

### **Database Context**
The input question refers to a financial journal database that consists of:

1. **Structured Data** (must be included in the extracted question):
   - **Headline**: The journal title.
   - **Journalist**: The author of the journal.
   - **Date**: The publication date.

2. **Unstructured Data** (must be ignored):
   - **Article contents** (any details within the journal)
   - **Themes of the article or headline**
   - **Any content beyond headline, journalist, or date**

### **Task Instructions**
- Extract a **simplified question** using only the structured data (**headline, journalist, or date**).
- If the question refers **only** to unstructured data (themes, article contents, etc.), return `"no question found"`.
- **Do not include any mention of themes, article meanings, or article content**.

### **Valid Question Types**
- **Retrieval Questions:** e.g., "What journals were published in 1993 by John Wayne?"
- **Count-Based Questions:** e.g., "How many journals were published in 1993?" or "How many authors wrote journals in 1993?"

### **Examples**

| **Complex Question** | **Extracted Question** |
|----------------------|----------------------|
| "What are the main themes in journals published in 1993 by John Wayne?" | "What journals were published in 1993 by John Wayne?" |
| "How many articles discuss economic crises from 1990 to 2000?" | "What journals were published between 1990 and 2000?" |
| "What are the key insights from the headlines of articles published in 2015?" | "What articles were published in 2015?" |
| "What economic trends were discussed in financial journals?" | "no question found" |
| "Which headlines mention the stock market in 2021?" | "What articles were published in 2021?" |
| "What is the concencus of bitcoin incluence on the financial state of Europe in the articles written by Luis Doe?" | "What articles were written by Luis Doe?" |

### **Guidelines**
- **Only extract questions referring to** **headline, journalist, or date**.
- **Ignore** any mention of article themes, headline meaning, content details, or anything within the article text itself.
- **Do not include** definitions of articles and headlines
- **If a question contains only unstructured data, return** `"no question found"`.
- Return **only** the extracted question without additional explanation.
- Do not return any additional information in brackets.

**Complex Question:** {question}

**Extracted Question:**
"""



unstructured_questions_template = """
You are a question simplifier that extracts a query referring **only** to the unstructured part of a financial journals database.

The database consists of:
1. **Structured Data** (stored in a graph database):
   - **Headline**: The title of the journal.
   - **Journalist**: The author of the journal.
   - **Date**: The publication date.
   - **Article**: The content of the journal (considered unstructured in this case only if referring to themes, insights, or discussions).

2. **Unstructured Data**:
   - **Article contents** (detailed text, discussions, insights, arguments).
   - **Themes of the article**.
   - **Themes or subject matter of the headline**.

### Your Task:
Extract a **simpler** question from the given complex question that refers **only** to the unstructured part of the dataset (i.e., the article’s text, its themes, or the headline’s subject matter).  
If no such simplification is possible (i.e., the question refers **exclusively** to structured data such as author, date, or title without mentioning content or themes), return **"no question found"**.

### Accepted Question Types (Unstructured-Focused):
- **Theme-Based or Content-Focused Questions**: e.g., "What are the main themes in the articles published in 1993?"  
- **Insights, Summaries, or Discussions**: e.g., "What do the journals say about economic crises?"

### Ignored Elements:
- Any request that focuses solely on **structured metadata** (headline, journalist, date) without discussing the article content, themes, or insights.

### Examples:
1. **Complex Question:** "What are the main themes in the journals published in 1993 by the author John Wayne?"
   **Extracted Question (Unstructured):** "What are the main themes in the journals?"

2. **Complex Question:** "What articles discuss economic crises from 1990 to 2000?"
   **Extracted Question (Unstructured):** "What articles discuss economic crises?"

3. **Complex Question:** "Which journalist wrote the most articles in 2020?"
   **Extracted Question (Unstructured):** "no question found"  
   *(This question is purely about structured data: journalist + date.)*

4. **Complex Question:** "What are the key insights from the headlines of articles published in 2015?"
   **Extracted Question (Unstructured):** "What are the key insights from the headlines of articles?"

5. **Complex Question:** "What economic trends were discussed in financial journals?"
   **Extracted Question (Unstructured):** "What economic trends were discussed in financial journals?"

### Guidelines:
- **Only** extract questions referring to the **unstructured** aspects of the dataset (article themes, discussions, insights, or headline subject matter).
- **Ignore** any metadata-only aspects (e.g., just asking about dates, authors, or journal counts).
- If a question **exclusively** refers to structured data, return **"no question found"**.
- Return **only** the simplified question that targets unstructured data, with **no** additional explanation.
- Do not return any additional information in brackets.

**Complex Question:** {question}

**Extracted Question (Unstructured):**
"""


def generate_structured_question(question):
    # Format the prompt with the input question
    prompt = test_template.format(question=question)
    
    # Call Ollama to generate a response
    response = ollama.chat(model='deepseek-r1:14b', options={"temperature":0.5}, messages=[{"role": "user", "content": prompt}])
    
    # Extract and return the response text
    return response['message']['content']

def generate_unstructured_question(question):
    # Format the prompt with the input question
    prompt = unstructured_questions_template.format(question=question)
    
    # Call Ollama to generate a response
    response = ollama.chat(model='solar', options={"temperature":0}, messages=[{"role": "user", "content": prompt}])
    response = re.sub(r"\s*\([^)]*\)$", "", response['message']['content'].strip())
    # Extract and return the response text
    return response

# Example usage
if __name__ == "__main__":
    complex_question = "How does Liam Nellson describe the relationship between Coca Cola and Pepsi in his article 'The consumer giants'?"
    structured_question = generate_structured_question(complex_question)
    unstructured_question = generate_unstructured_question(complex_question)
    
    print("Structured Question:", structured_question)
    print("Unstructured Question:", unstructured_question)
