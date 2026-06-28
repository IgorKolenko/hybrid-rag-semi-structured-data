from setfit import SetFitModel
import sys
import json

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
    question = sys.argv[1]
    classification = classification_with_bert(question)

    print(json.dumps({
        "classification": classification
    }))