import ollama
import re
import torch
from setfit import SetFitModel

def clean_classification(input_text: str) -> str:
   # Split the text into lines
   lines = input_text.splitlines()
    
   # Find the index of the line containing '</think>'
   start_index = next((i for i, line in enumerate(lines) if '</think>' in line), -1)
    
   # If '</think>' is found, take everything after it
   if start_index != -1:
      lines = lines[start_index + 1:]
    
   # Join the remaining lines and remove whitespaces
   cleaned_text = "".join(lines).strip()
    
   # Remove "**Answer:**" and "Answer:"
   cleaned_text = re.sub(r"\*\*Answer:\*\*|Answer:", "", cleaned_text).strip()
    
   # Check for specific substrings in cleaned text
   if "Metadata-Only Questions" in cleaned_text:
      return "Metadata-Only Questions"
   if "Content-Only Questions" in cleaned_text:
      return "Content-Only Questions"
   if "Hybrid / Filtered + Content Questions" in cleaned_text:
      return "Hybrid / Filtered + Content Questions"
   if "Questions With Content" in cleaned_text:
      return "Questions With Content"
    
   return "None"

def get_question_classification(question):
   has_metadata_template = """
   You are a question classifier that determines whether a user’s question refers **only to structured metadata** or also involves the **unstructured text content** of financial articles.

   The dataset has two main parts:
   1. **Structured Metadata (Graph DB)**: includes authors, publication dates, titles, publishers, and article-level counts (likes, dislikes, shares), as well as relationships like co-authorship.
   2. **Unstructured Content (Vector DB)**: includes the full article text—descriptions, discussions, themes, arguments, insights, etc.

   ### Your Task:
   Given a user’s question, classify it into one of the following two categories:

   1. **Metadata-Only Questions**:
      - These questions **only reference structured metadata** such as authors, dates, publishers, titles, share/like/dislike counts, and co-authorships.
      - They do **not involve or imply any reference to the article’s actual textual content**.
      - Example: "Which author wrote the most articles in 2021?"
      - Example: "How many likes does the article titled 'Market Analysis 2022' have?"
      - Example: "List all articles from Reuters published in 2008."

   2. **Questions With Content**:
      - These questions **involve or refer to the actual article text**, including topics, themes, arguments, summaries, discussions, or conclusions.
      - They may or may not include metadata filtering (e.g., date, author, publisher), but they require accessing the **unstructured content**.
      - Example: "What do the articles say about inflation in emerging markets?"
      - Example: "Summarize the key points from articles by Jane Smith on climate change."
      - Example: "Which 2022 articles published by CNBC with over 5000 likes discuss 'quantitative easing'?"

   ### Instructions:
   1. Read the user’s question carefully.
   2. If the question is **only about metadata** (authors, dates, likes, titles, etc.), classify it as **Metadata-Only Questions**.
   3. If the question involves **any reference to article content**, such as asking what articles say, discuss, mention, or conclude, classify it as **Questions With Content**.
   4. Output **only the category name**, with no extra text, explanation, or commentary.

   ### More Examples:
   - "How many articles were published in 2020?" → **Metadata-Only Questions**
   - "Summarize the discussion on 'quantitative easing' from the latest article." → **Questions With Content**
   - "Which articles from Jane Smith discuss risk mitigation strategies?" → **Questions With Content**
   - "What is the publication date of the article titled 'Financial Markets Overview'?" → **Metadata-Only Questions**
   - "Give me the main conclusions from the article 'Crypto Market Shifts'." → **Questions With Content**
   - "Which 2021 articles by John Doe mention climate change?" → **Questions With Content**
   - "What is the number of likes for the article titled 'Tech Boom 2022'?" → **Metadata-Only Questions**
   - "List articles published by The Economist that have over 5000 shares and discuss 'investment trends'." → **Questions With Content**
   - "How many articles were published by Forbes which have more likes than dislikes?" → **Metadata-Only Questions**
   - "What strategies does Microsoft employ to mitigate inflation discussed in the articles written by Oliver Watson that have over 2000 shares?" → **Questions With Content**
   - "How many authors have written articles that were published by The New York Times that have more dislikes than shares?" → **Metadata-Only Questions**
   - "Which articles that were published between 2006 and 2010 have exactly 2000 shares?" → **Metadata-Only Questions**
   - "Who were the writters of articles published by The Economist that were also written by Tom Stone?" → **Metadata-Only Questions**
   - "How many articles published by The New York Times in 2006 have more dislikes than likes?" → **Metadata-Only Questions**
   - "How many articles were wrritten by Hans Howling in 2006 that were published by The New York Times and Forbes?" → **Metadata-Only Questions**
   - "How did Tesla’s stock performance in the second quarter compare to Rivian’s results in the articles written by Jason Bennett?" → **Questions With Content**
   - "What were the key insights from the article written by Sophia Chen on March 10th, 2019, regarding the impact of rising interest rates on mortgage markets?" → **Questions With Content**
   - "How much does Walmart anticipate its supply chain costs to increase in the upcoming fiscal year, as discussed in the article titled ‘Walmart Faces Higher Logistics Expenses’?" → **Questions With Content**
   - "What were the primary reasons behind Amazon’s better-than-expected holiday season sales, as explained in the article published by CNBC in January of 2021 which has more likes than shares?" → **Questions With Content**
   - "What were the financial consequences of the European Union imposing new tariffs on Chinese electric vehicles, as detailed in the articles published by Business Insider which have more than 2000 dislikes?" → **Questions With Content**
   - "Which articles written by Luis Wayne and published in October of 2010 have over 3000 dislikes?" → **Metadata-Only Questions**
   - "How many articles published by Forbes in Janurary of 2010 have more likes than shares?" → **Metadata-Only Questions**
   - "Which author wrote the latest article published by The New York Times?" → **Metadata-Only Questions**
   - "Which publisher released the most-shared article written by John Oliver?" → **Metadata-Only Questions**
   - "How many likes does the oldest article written by Antonio Kemp and published by Bloomberg have?" → **Metadata-Only Questions**
   - "On what date was the oldest Financial Times article with over 3000 shares published?" → **Metadata-Only Questions**

   ---

   **User’s Question**: {question}

   **Answer**:
   Question Type:
   """

   is_hybrid_template = template = """
   You are a question classifier that determines whether a question involving **article content** also includes **structured metadata filters** (such as author, date, publisher, or article-level counts like likes/shares), or is **purely about the content itself**.

   The dataset has two components:
   1. **Structured Metadata (Graph DB)**: includes authors, publication dates, titles, publishers, share/like/dislike counts, and author relationships.
   2. **Unstructured Content (Vector DB)**: includes article text — such as topics, summaries, arguments, themes, insights, or discussions.

   ### Your Task:
   Classify the input question into one of these two categories:

   1. **Content-Only Questions**:
      - The question is entirely about the **article’s text content**.
      - It does **not** include any filters or constraints based on metadata like author names, publication dates, publishers, or counts.
      - Example: "What do the articles say about inflation?"
      - Example: "Summarize the arguments made about ESG investing."
      - Example: "What themes are discussed in the articles about digital currencies?"

   2. **Hybrid / Filtered + Content Questions**:
      - The question involves **both structured metadata** (like authors, dates, publishers, counts, etc.) **and** the **article’s content**.
      - The metadata may be used to filter or narrow down which content is being asked about.
      - Example: "What did Jane Smith write about market volatility in 2022?"
      - Example: "Which articles from Bloomberg that have over 1000 likes discuss crypto adoption?"
      - Example: "Summarize the main points from the article titled 'The Future of Banking' published by CNBC."

   ### Instructions:
   1. Carefully read the input question.
   2. If it asks only about **content** and contains no mention of metadata, classify it as **Content-Only Questions**.
   3. If it involves **both content and metadata** (e.g. author, date, publisher, counts), classify it as **Hybrid / Filtered + Content Questions**.
   4. Output only the classification label — do **not** include explanations or extra text.

   ### More Examples:
   - "Summarize the discussion on 'quantitative easing' from the latest article." → **Hybrid / Filtered + Content Questions**
   - "Which articles from Jane Smith discuss risk mitigation strategies?" → **Hybrid / Filtered + Content Questions**
   - "Give me the main conclusions from the article 'Crypto Market Shifts'." → **Hybrid / Filtered + Content Questions**
   - "Which 2021 articles by John Doe mention climate change?" → **Hybrid / Filtered + Content Questions**
   - "List articles published by The Economist that have over 5000 shares and discuss 'investment trends'." → **Hybrid / Filtered + Content Questions**
   - "What strategies does Microsoft employ to mitigate inflation discussed in the articles written by Oliver Watson that have over 2000 shares?" → **Hybrid / Filtered + Content Questions**
   - "How did Tesla’s stock performance in the second quarter compare to Rivian’s results in the articles written by Jason Bennett?" → **Hybrid / Filtered + Content Questions**
   - "What were the key insights from the article written by Sophia Chen on March 10th, 2019, regarding the impact of rising interest rates on mortgage markets?" → **Hybrid / Filtered + Content Questions**
   - "How much does Walmart anticipate its supply chain costs to increase in the upcoming fiscal year, as discussed in the article titled ‘Walmart Faces Higher Logistics Expenses’?" → **Hybrid / Filtered + Content Questions**
   - "What were the primary reasons behind Amazon’s better-than-expected holiday season sales, as explained in the article published by CNBC in January of 2021 which has more likes than shares?" → **Hybrid / Filtered + Content Questions**
   - "What were the financial consequences of the European Union imposing new tariffs on Chinese electric vehicles, as detailed in the articles published by Business Insider which have more than 2000 dislikes?" → **Hybrid / Filtered + Content Questions**
   - "What insights do the articles provide about Tesla’s long-term strategy?" → **Content-Only Questions**
   - "What are the main arguments surrounding inflation in the U.S. economy?" → **Content-Only Questions**
   - "What are the key developments in Apple’s approach to data privacy?" → **Content-Only Questions**
   - "What conclusions are drawn about the impact of social media on consumer behavior?" → **Content-Only Questions**
   - "How do the articles describe trends in remote work post-pandemic?" → **Content-Only Questions**
   - "What do the articles say about government intervention in the housing market?" → **Content-Only Questions**
   - "Explain the main arguments made about central bank policies." → **Content-Only Questions**
   - "What trends in consumer spending are discussed across the articles?" → **Content-Only Questions**
   - "What insights do the articles provide about corporate responses to labor shortages?" → **Content-Only Questions**

   ---

   **User’s Question**: {question}

   **Answer**:  
   Question Type:
   """

   # Format the has metadata prompt with the input question
   prompt = has_metadata_template.format(question=question)
    
   # Call Ollama to generate a response
   response = ollama.chat(model='deepseek-r1:8b', messages=[{"role": "user", "content": prompt}])

   # Clean and get classification
   response = response['message']['content'].strip()
   classification = clean_classification(response)

   if classification == "Metadata-Only Questions":
      return classification
   
   # Format the is hybrid prompt with the input question
   prompt = is_hybrid_template.format(question=question)
    
   # Call Ollama to generate a response
   response = ollama.chat(model='deepseek-r1:8b', messages=[{"role": "user", "content": prompt}])

   # Clean and get classification
   response = response['message']['content'].strip()
   classification = clean_classification(response)

   torch.cuda.empty_cache()

    
   # Extract and return the response text
   return classification

def get_metadata_content_classification(question):
   has_metadata_template = """
   You are a question classifier that determines whether a user’s question refers **only to structured metadata** or also involves the **unstructured text content** of financial articles.

   The dataset has two main parts:
   1. **Structured Metadata (Graph DB)**: includes authors, publication dates, titles, publishers, and article-level counts (likes, dislikes, shares), as well as relationships like co-authorship.
   2. **Unstructured Content (Vector DB)**: includes the full article text—descriptions, discussions, themes, arguments, insights, etc.

   ### Your Task:
   Given a user’s question, classify it into one of the following two categories:

   1. **Metadata-Only Questions**:
      - These questions **only reference structured metadata** such as authors, dates, publishers, titles, share/like/dislike counts, and co-authorships.
      - They do **not involve or imply any reference to the article’s actual textual content**.
      - Example: "Which author wrote the most articles in 2021?"
      - Example: "How many likes does the article titled 'Market Analysis 2022' have?"
      - Example: "List all articles from Reuters published in 2008."

   2. **Questions With Content**:
      - These questions **involve or refer to the actual article text**, including topics, themes, arguments, summaries, discussions, or conclusions.
      - They may or may not include metadata filtering (e.g., date, author, publisher), but they require accessing the **unstructured content**.
      - Example: "What do the articles say about inflation in emerging markets?"
      - Example: "Summarize the key points from articles by Jane Smith on climate change."
      - Example: "Which 2022 articles published by CNBC with over 5000 likes discuss 'quantitative easing'?"

   ### Instructions:
   1. Read the user’s question carefully.
   2. If the question is **only about metadata** (authors, dates, likes, titles, etc.), classify it as **Metadata-Only Questions**.
   3. If the question involves **any reference to article content**, such as asking what articles say, discuss, mention, or conclude, classify it as **Questions With Content**.
   4. Output **only the category name**, with no extra text, explanation, or commentary.

   ---

   **User’s Question**: {question}

   **Answer**:
   Question Type:
   """

   # Format the has metadata prompt with the input question
   prompt = has_metadata_template.format(question=question)
    
   # Call Ollama to generate a response
   response = ollama.chat(model='metadata-content-classifier:latest', messages=[{"role": "user", "content": prompt}], stream=False)

   # Clean and get classification
   # response = response['message']['content'].strip()
   # classification = clean_classification(response)

   torch.cuda.empty_cache()

   return response

def classification_with_bert(question):
   label_map_reverse = {
      0: "Metadata-Only Questions",
      1: "Content-Only Questions",
      2: "Hybrid / Filtered + Content Questions"
   }

   model = SetFitModel.from_pretrained("./full_question_classifier")

   pred = model.predict([question])[0].item()
   print(pred)

   return label_map_reverse[pred]


# Example usage
if __name__ == "__main__":
    # Get question from user
    user_question = input("Enter your question: ")
    classification = classification_with_bert(user_question)
    
    print("Classification: " + classification)