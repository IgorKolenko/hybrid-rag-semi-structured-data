import ollama


def get_question_classification(question):
   template = """
   You are a question classifier that determines which part(s) of a financial articles dataset the user wants to query.

   The dataset has two main parts:
   1. **Structured Metadata (Graph DB)**: authors, publication dates, titles of articles, counts of articles, co-author relationships, etc.
   2. **Unstructured Content (Vector DB)**: the actual text of the articles (descriptions, arguments, discussions, themes, insights, etc.).

   ### Your Task:
   Given a user’s question, decide which of the following categories it belongs to:

   1. **Metadata-Only Questions**:
      - The user is asking about authors, dates, titles of articles, counts of articles, or other purely structured data. The content of the text is not mentioned at all.
      - Example: "Which author wrote the most articles in 2021?"
      - Example: "What articles were written by John Doe in 2007?"
      - Example: "How many articles were published between 2010 and 2015?"

   2. **Content-Only Questions**:
      - The user is asking about the text content, themes, or conclusions within the articles (unstructured data).The authors, dates and titles are not mentioned at all.
      - Example: "What do the articles say about cryptocurrency regulation?"
      - Example: "What new trends in risk management are discussed in the articles?"

   3. **Hybrid / Filtered + Content Questions**:
      - The user is asking about both metadata and text content; for example, filtering by author/date and also wanting to retrieve or analyze the articles’ textual content.
      - Example: "How many articles did John Doe write that mention 'machine learning'?"
      - Example: "List all articles from 2022 by Jane Smith that discuss 'Dark Pools'."

   ### Instructions:
   1. Read the user’s complex question carefully.
   2. Identify if it is **purely about metadata** (authors, dates, counts), **purely about content** (themes, arguments, textual topics), or a **combination** (requires both metadata filtering and content retrieval).
   3. Output the **question type** in natural language, choosing one of:
      - "Metadata-Only Questions"
      - "Content-Only Questions"
      - "Hybrid / Filtered + Content Questions"
   4. Output ONLY the category name without any explanations, apologies, or additional text.

   ### More Examples:
   - "How many articles were published in 2020?" → **Metadata-Only Questions**
   - "Summarize the discussion on 'quantitative easing' from the latest article." → **Content-Only Questions**
   - "Which articles from Jane Smith discuss risk mitigation strategies?" → **Hybrid / Filtered + Content Questions**
   - "What is the publication date of the article titled 'Financial Markets Overview'?" → **Metadata-Only Questions**
   - "Give me the main conclusions from the article 'Crypto Market Shifts'." → **Content-Only Questions**
   - "Which 2021 articles by John Doe mention climate change?" → **Hybrid / Filtered + Content Questions**

   ---

   **User’s Question**: {question}

   **Answer**:
   Question Type:
   """
   # Format the prompt with the input question
   prompt = template.format(question=question)
    
   # Call Ollama to generate a response
   response = ollama.chat(model='mistral', messages=[{"role": "user", "content": prompt}])
    
   # Extract and return the response text
   return response['message']['content'].strip()

# Example usage
if __name__ == "__main__":
    complex_question = "What articles were published by Olivia Olivson in the periods between 2010 and 2012?"
    simplified_question = generate_simplified_question(complex_question)
    
    print(simplified_question)