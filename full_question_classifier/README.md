---
tags:
- setfit
- sentence-transformers
- text-classification
- generated_from_setfit_trainer
widget:
- text: Which author wrote the article with exactly 1000 likes and 200 shares?
- text: What insights about online grocery delivery are discussed in the article written
    by Isabella Romero on January 28th, 2021?
- text: What insights are shared about the growth of renewable industries?
- text: What strategies are construction firms using to accelerate project completion?
- text: In the article titled 'Major Airlines Launch Ultra-Long-Haul Routes Between
    Europe and Australia', what passenger demand trends are described?
metrics:
- accuracy
pipeline_tag: text-classification
library_name: setfit
inference: true
base_model: google-bert/bert-base-uncased
model-index:
- name: SetFit with google-bert/bert-base-uncased
  results:
  - task:
      type: text-classification
      name: Text Classification
    dataset:
      name: Unknown
      type: unknown
      split: test
    metrics:
    - type: accuracy
      value: 1.0
      name: Accuracy
---

# SetFit with google-bert/bert-base-uncased

This is a [SetFit](https://github.com/huggingface/setfit) model that can be used for Text Classification. This SetFit model uses [google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) as the Sentence Transformer embedding model. A [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) instance is used for classification.

The model has been trained using an efficient few-shot learning technique that involves:

1. Fine-tuning a [Sentence Transformer](https://www.sbert.net) with contrastive learning.
2. Training a classification head with features from the fine-tuned Sentence Transformer.

## Model Details

### Model Description
- **Model Type:** SetFit
- **Sentence Transformer body:** [google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased)
- **Classification head:** a [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) instance
- **Maximum Sequence Length:** 512 tokens
- **Number of Classes:** 3 classes
<!-- - **Training Dataset:** [Unknown](https://huggingface.co/datasets/unknown) -->
<!-- - **Language:** Unknown -->
<!-- - **License:** Unknown -->

### Model Sources

- **Repository:** [SetFit on GitHub](https://github.com/huggingface/setfit)
- **Paper:** [Efficient Few-Shot Learning Without Prompts](https://arxiv.org/abs/2209.11055)
- **Blogpost:** [SetFit: Efficient Few-Shot Learning Without Prompts](https://huggingface.co/blog/setfit)

### Model Labels
| Label | Examples                                                                                                                                                                                                                                                                                                                                                                                            |
|:------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 0     | <ul><li>'What is the maximum number of shares for articles published in 2006?'</li><li>"What date was the article titled 'Tech Boom 2022' published?"</li><li>"How many likes does the article titled 'Corporate Earnings Watch' have?"</li></ul>                                                                                                                                                   |
| 2     | <ul><li>'What developments in pharmaceutical research are discussed in the article written by Natalia Petrova and Daniel Li?'</li><li>'What concerns about food security are raised in the article published by Global Agriculture Weekly on June 5th, 2022?'</li><li>'What changes in global tourism are discussed in the article published by Reuters that has more than 4,000 shares?'</li></ul> |
| 1     | <ul><li>'What innovations are companies introducing in mobile technology?'</li><li>'What challenges are discussed in developing large-scale hydrogen fuel projects?'</li><li>'What challenges are discussed in professional sports management?'</li></ul>                                                                                                                                           |

## Evaluation

### Metrics
| Label   | Accuracy |
|:--------|:---------|
| **all** | 1.0      |

## Uses

### Direct Use for Inference

First install the SetFit library:

```bash
pip install setfit
```

Then you can load this model and run inference.

```python
from setfit import SetFitModel

# Download from the 🤗 Hub
model = SetFitModel.from_pretrained("setfit_model_id")
# Run inference
preds = model("What insights are shared about the growth of renewable industries?")
```

<!--
### Downstream Use

*List how someone could finetune this model on their own dataset.*
-->

<!--
### Out-of-Scope Use

*List how the model may foreseeably be misused and address what users ought not to do with the model.*
-->

<!--
## Bias, Risks and Limitations

*What are the known or foreseeable issues stemming from this model? You could also flag here known failure cases or weaknesses of the model.*
-->

<!--
### Recommendations

*What are recommendations with respect to the foreseeable issues? For example, filtering explicit content.*
-->

## Training Details

### Training Set Metrics
| Training set | Min | Median  | Max |
|:-------------|:----|:--------|:----|
| Word count   | 6   | 12.5340 | 40  |

| Label | Training Sample Count |
|:------|:----------------------|
| 0     | 372                   |
| 1     | 360                   |
| 2     | 341                   |

### Training Hyperparameters
- batch_size: (16, 16)
- num_epochs: (1, 1)
- max_steps: -1
- sampling_strategy: oversampling
- num_iterations: 20
- body_learning_rate: (2e-05, 2e-05)
- head_learning_rate: 2e-05
- loss: CosineSimilarityLoss
- distance_metric: cosine_distance
- margin: 0.25
- end_to_end: False
- use_amp: False
- warmup_proportion: 0.1
- l2_weight: 0.01
- seed: 42
- eval_max_steps: -1
- load_best_model_at_end: False

### Training Results
| Epoch  | Step | Training Loss | Validation Loss |
|:------:|:----:|:-------------:|:---------------:|
| 0.0007 | 1    | 0.2447        | -               |
| 0.0373 | 50   | 0.1881        | -               |
| 0.0745 | 100  | 0.0078        | -               |
| 0.1118 | 150  | 0.0008        | -               |
| 0.1490 | 200  | 0.0004        | -               |
| 0.1863 | 250  | 0.0003        | -               |
| 0.2235 | 300  | 0.0003        | -               |
| 0.2608 | 350  | 0.0002        | -               |
| 0.2981 | 400  | 0.0002        | -               |
| 0.3353 | 450  | 0.0002        | -               |
| 0.3726 | 500  | 0.0002        | -               |
| 0.4098 | 550  | 0.0002        | -               |
| 0.4471 | 600  | 0.0002        | -               |
| 0.4844 | 650  | 0.0001        | -               |
| 0.5216 | 700  | 0.0001        | -               |
| 0.5589 | 750  | 0.0001        | -               |
| 0.5961 | 800  | 0.0001        | -               |
| 0.6334 | 850  | 0.0001        | -               |
| 0.6706 | 900  | 0.0001        | -               |
| 0.7079 | 950  | 0.0001        | -               |
| 0.7452 | 1000 | 0.0001        | -               |
| 0.7824 | 1050 | 0.0001        | -               |
| 0.8197 | 1100 | 0.0001        | -               |
| 0.8569 | 1150 | 0.0001        | -               |
| 0.8942 | 1200 | 0.0001        | -               |
| 0.9314 | 1250 | 0.0001        | -               |
| 0.9687 | 1300 | 0.0001        | -               |

### Framework Versions
- Python: 3.12.12
- SetFit: 1.1.3
- Sentence Transformers: 5.2.0
- Transformers: 4.57.6
- PyTorch: 2.9.0+cu126
- Datasets: 4.0.0
- Tokenizers: 0.22.2

## Citation

### BibTeX
```bibtex
@article{https://doi.org/10.48550/arxiv.2209.11055,
    doi = {10.48550/ARXIV.2209.11055},
    url = {https://arxiv.org/abs/2209.11055},
    author = {Tunstall, Lewis and Reimers, Nils and Jo, Unso Eun Seo and Bates, Luke and Korat, Daniel and Wasserblat, Moshe and Pereg, Oren},
    keywords = {Computation and Language (cs.CL), FOS: Computer and information sciences, FOS: Computer and information sciences},
    title = {Efficient Few-Shot Learning Without Prompts},
    publisher = {arXiv},
    year = {2022},
    copyright = {Creative Commons Attribution 4.0 International}
}
```

<!--
## Glossary

*Clearly define terms in order to be accessible across audiences.*
-->

<!--
## Model Card Authors

*Lists the people who create the model card, providing recognition and accountability for the detailed work that goes into its construction.*
-->

<!--
## Model Card Contact

*Provides a way for people who have updates to the Model Card, suggestions, or questions, to contact the Model Card authors.*
-->