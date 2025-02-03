from datasets import load_dataset
#from GraphGeneration.createKG import create_kg

# Imports for coreference resolution
#from allennlp.predictors.predictor import Predictor
#import allennlp_models.coref
#from graph_const_using_graph_transformers import graph_transformer_construct
#from lightrag_graph_const import graph_const
from qdrant_store_data import store_paragraphs_in_qdrant

###############################
# COREFERENCE-RESOLUTION CODE #
###############################
#def load_predictor():
#    """
#    Load the AllenNLP co-reference resolution model.
#    Make sure you have the file 'coref-spanbert-large-2021.03.10.tar.gz'
#    downloaded to the './predictor/' folder, or provide a full path.
#    """
#    predictor = Predictor.from_path(
#        "./predictor/coref-spanbert-large-2021.03.10.tar.gz"
#    )
#    return predictor

#def resolve_coreferences(text, predictor):
#    """
#    Resolve co-references within the given text using the specified predictor.
#   """
#    resolved_text = predictor.coref_resolved(text)
#    return resolved_text

######################
# DATA-LOADING CODE  #
######################
def load_data():
    # Use the standard "squad" dataset name
    dataset = load_dataset("squad", split="train")
    
    # Filter to keep only the rows whose title is "University_of_Notre_Dame"
    filtered_dataset = dataset.filter(lambda x: x["title"] == "University_of_Notre_Dame")

    # Collect unique paragraphs
    unique_paragraphs = set()
    for row in filtered_dataset:
        context_text = row["context"]
        unique_paragraphs.add(context_text)

    unique_paragraphs_list = list(unique_paragraphs)
    print(f"Found {len(unique_paragraphs_list)} unique paragraphs.")
    
    # ----- NEW: Resolve co-references for each paragraph -----
    #predictor = load_predictor()  # load the AllenNLP predictor once
    #resolved_paragraphs_list = []
    
    #for paragraph in unique_paragraphs_list:
    #    resolved_paragraph = resolve_coreferences(paragraph, predictor)
    #    resolved_paragraphs_list.append(resolved_paragraph)
    
    # Return the co-reference resolved paragraphs
    return unique_paragraphs_list

######################
# MAIN EXECUTION FLOW#
######################
if __name__ == "__main__":
    paragraph_list = load_data()
    store_paragraphs_in_qdrant(paragraph_list, collection_name="university_of_notre_dame")
    #graph_const(paragraph_list)

    #paragraph_dict = {"University_of_Notre_Dame": paragraph_list}
    #create_kg(paragraph_dict)
