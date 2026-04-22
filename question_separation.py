import ollama
import torch

metadata_extraction_template = """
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
- **If the question references a name of a publisher**, return: publisher: Publisher's Name
- **If the question references a specific number of likes, or most or least number of likes, or whether the likes are greater or fewer than a certain number, dislikes, or shares**, return: likes: Number Of Likes or likes: most(or least) amount or likes: more(or less) than [certain number] or likes: more(or less) than dislikes(or shares)
- **If the question references a specific number of dislikes, or most or least number of dislikes, or whether the dislikes are greater or fewer than a certain number, likes, or shares**, return: dislikes: Number Of Disikes or dislikes: most(or least) amount or dislikes: more(or less) than [certain number] or dislikes: more(or less) than likes(or shares)
- **If the question references a specific number of shares, or most or least number of shares, or whether the shares are greater or fewer than a certain number, dislikes, or likes**, return: shares: Number Of Shares or shares: most(or least) amount or shares: more(or less) than [certain number] or shares: more(or less) than dislikes(or likes)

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

8. Question: "What is stated about climate change in the articles published by The Economist that have more than 2000 likes?"
   Output:
   publisher: The Economist
   likes: more than 2000

9. Question: "What is Microsofts risk management strategy in articles written by Henry Williams that have more dislikes than likes?"
   Output:
   author: Henry Williams
   dislikes: more than likes

10. Question: "What investment strategies does Sony written in the articles that have 3000 shares?"
   Output:
   shares: 3000

11. Question: "Identify articles from 2011 to 2017 with over 7558 dislikes that talk about cryptocurrency regulation."
   Output:
   date: 1.1.2011 - 1.1.2017
   dislikes: more than 7558

12. Question: "What does Liam Lukas write in his articles about Walmarts supply chain disruptions published by Forbes in 2007?"
   Output:
   author: Liam Lukas
   publisher: Forbes
   date: 1.1.2007 - 31.12.2007

13. Question: "What is written about Fords expected share increase in the most liked article published by Wall Street Journal?"
   Output:
   likes: most amount
   publisher: Wall Street Journal

14. Question: In the least disliked article written by Willy West, what are the key products that are expected to have a price increase?"
   Output:
   dislikes: least amount
   author: Willy West

**Complex Question:** {question}

**Extracted Question:**
"""


def generate_structured_question(question):
    # Format the prompt with the input question
    prompt = metadata_extraction_template.format(question=question)
    
    # Call Ollama to generate a response
    response = ollama.chat(model='deepseek-r1:14b', options={"temperature":0.5}, messages=[{"role": "user", "content": prompt}])

    torch.cuda.empty_cache()
    
    # Extract and return the response text
    return response['message']['content']

# Example usage
if __name__ == "__main__":
    complex_question = "What do the articles published by Forbes with less than a 1000 dislikes say about steps to combat inflation?"
    structured_question = generate_structured_question(complex_question)
    
    print("Extracted data:", structured_question)
