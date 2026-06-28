# Applying Retrieval-Augmented Generation to Semi-Structured Data Using a Hybrid Vector–Graph Database Approach

This repository contains the implementation and evaluation materials for three Retrieval-Augmented Generation (RAG) pipelines designed for question answering over a semi-structured dataset of financial news articles.

The project compares the following approaches:

1. **Hybrid RAG pipeline** — combines graph-based querying over structured article metadata with vector-based retrieval over article content.
2. **Naive RAG pipeline** — uses a baseline vector-retrieval approach over article content.
3. **Advanced RAG pipeline** — uses dense and sparse retrieval combined with cross-encoder reranking.

The hybrid pipeline is intended to support three types of questions:

- **Metadata-only questions**, answered using structured data stored in Neo4j.
- **Content-only questions**, answered using semantically retrieved article content.
- **Hybrid questions**, which first apply metadata constraints and then retrieve relevant article content from the filtered set.

---

## Prerequisites

Before creating the Python environments, install and configure the following software:

- [Anaconda](https://www.anaconda.com/) for managing Python environments.
- [Ollama](https://ollama.com/) for running local language and embedding models.
- [Qdrant](https://qdrant.tech/) for vector storage and retrieval.
- [Neo4j](https://neo4j.com/) for the graph database.

A hosted Neo4j Aura instance is recommended, although a local Neo4j installation can also be used.

Ensure that the Neo4j connection URI, username, password, Qdrant host, and other configuration values are correctly set in the project's code. Do not commit database credentials or API keys to the repository.

The file `dataset.csv` must be located in the project root directory before building the databases.

---

## Python Environments

This project uses two separate Conda environments:

| Environment | Used for |
| --- | --- |
| `hybridragenv` | Hybrid RAG pipeline, Naive RAG pipeline, and initial database construction |
| `advancedragenv` | Advanced RAG pipeline and advanced retrieval collection creation |

The Python version used for this project is **Python 3.10.16**.

Create and activate the environments:

```bash
conda create -n hybridragenv python=3.10.16
conda create -n advancedragenv python=3.10.16
```

Activate an environment with:

```bash
conda activate hybridragenv
```

or:

```bash
conda activate advancedragenv
```

---

## Installing Dependencies

Store the dependency inventories in the following files:

```text
requirements-hybridragenv.txt
requirements-advancedragenv.txt
```

Install the dependencies for each environment separately.

### Hybrid and Naive RAG environment

```bash
conda activate hybridragenv
pip install -r requirements-hybridragenv.txt
```

### Advanced RAG environment

```bash
conda activate advancedragenv
pip install -r requirements-advancedragenv.txt
```

> **Note:** The listed environments include Windows-specific packages such as `pywin32`. When using another operating system or a different GPU/CUDA configuration, PyTorch may need to be installed using the appropriate platform-specific command before installing the remaining packages.

---

## Ollama Models

Start the Ollama service and download the required models.

```bash
ollama pull llama3.1
ollama pull qwen3:8b
ollama pull tomasonjo/llama3-text2cypher-demo:8b_16bit
ollama pull deepseek-r1:14b
ollama pull nomic-embed-text
```

The models are used for the following purposes:

| Model | Purpose |
| --- | --- |
| `llama3.1` | Question answering for metadata-only and hybrid pipeline stages |
| `qwen3:8b` | Question answering for content-only retrieval |
| `tomasonjo/llama3-text2cypher-demo:8b_16bit` | Natural-language-to-Cypher query generation |
| `deepseek-r1:14b` | Metadata filter extraction |
| `nomic-embed-text` | Embedding generation for vector indexing and retrieval |

---

## Database Setup

The project uses both Neo4j and Qdrant.

- **Neo4j** stores structured article metadata, including article titles, authors, publication dates, publishers, likes, dislikes, and shares.
- **Qdrant** stores vector embeddings used for semantic retrieval over article content and metadata representations.

Before continuing, ensure that:

1. Qdrant is running and accessible.
2. Neo4j is running and the connection credentials are configured.
3. Ollama is running.
4. `dataset.csv` is located in the root project directory.

### Build Hybrid and Naive RAG Databases

Activate the hybrid environment and run:

```bash
conda activate hybridragenv
python build_databases.py
```

This script creates and populates the databases and collections required by the Hybrid RAG and Naive RAG pipelines.

### Build the Advanced RAG Collection

After the initial database setup is complete, activate the advanced environment and run:

```bash
conda activate advancedragenv
cd advanced_rag_codes
python advanced_rag_collection_creator.py
cd ..
```

This script creates the vector collection required by the Advanced RAG pipeline.

---

## Running the Pipelines

All pipeline scripts run interactively. After starting a script, enter a natural-language question when prompted. The pipeline displays its intermediate processing steps and returns the final generated answer.

### Hybrid RAG Pipeline

Run from the `hybridragenv` environment:

```bash
conda activate hybridragenv
python hybrid_rag_main.py
```

### Naive RAG Pipeline

Run from the `hybridragenv` environment:

```bash
conda activate hybridragenv
python naive_rag_main.py
```

### Advanced RAG Pipeline

Run from the `advancedragenv` environment:

```bash
conda activate advancedragenv
python advanced_rag_codes/advanced_rag_pipeline.py
```

---

## Evaluation Questions

The repository includes an Excel workbook containing the questions used to evaluate the three pipelines.

The evaluation dataset contains 64 manually written questions, divided into three categories:

- **Metadata-only questions (24)**
- **Content-only questions (20)**
- **Hybrid questions (20)**

For metadata-only questions, the workbook includes the expected ground-truth answer. For hybrid questions, it includes the title of the golden article from which the correct answer can be obtained.

---

## Dependency Inventory: `requirements-hybridragenv.txt`

```text
absl-py==2.2.2
accelerate==1.13.0
aiohappyeyeballs==2.4.6
aiohttp==3.11.13
aiosignal==1.3.2
annotated-types==0.7.0
anyio==4.8.0
async-timeout==4.0.3
attrs==25.1.0
bert-score==0.3.13
certifi==2025.1.31
charset-normalizer==3.4.1
click==8.1.8
colorama==0.4.6
contourpy==1.3.1
cycler==0.12.1
dataclasses-json==0.6.7
datasets==4.7.0
dill==0.4.0
evaluate==0.4.6
exceptiongroup==1.2.2
filelock==3.18.0
fonttools==4.57.0
frozenlist==1.5.0
fsspec==2025.3.0
greenlet==3.1.1
grpcio==1.70.0
grpcio-tools==1.70.0
h11==0.14.0
h2==4.2.0
hpack==4.1.0
httpcore==1.0.7
httpx==0.28.1
httpx-sse==0.4.0
huggingface-hub==0.30.2
hyperframe==6.1.0
idna==3.10
Jinja2==3.1.6
joblib==1.4.2
jsonpatch==1.33
jsonpointer==3.0.0
kiwisolver==1.4.8
langchain==0.3.19
langchain-community==0.3.18
langchain-core==0.3.40
langchain-ollama==0.2.3
langchain-text-splitters==0.3.6
langsmith==0.3.11
MarkupSafe==3.0.2
marshmallow==3.26.1
matplotlib==3.10.1
mpmath==1.3.0
multidict==6.1.0
multiprocess==0.70.18
mypy-extensions==1.0.0
neo4j==5.28.1
networkx==3.4.2
nltk==3.9.1
numpy==1.26.4
ollama==0.4.7
orjson==3.10.15
packaging==24.2
pandas==2.2.3
pillow==11.1.0
pip==25.0.1
portalocker==2.10.1
propcache==0.3.0
protobuf==5.29.3
psutil==7.2.2
pyarrow==23.0.1
pydantic==2.10.6
pydantic_core==2.27.2
pydantic-settings==2.8.1
pyparsing==3.2.3
python-dateutil==2.9.0.post0
python-dotenv==1.0.1
pytz==2025.1
pywin32==308
PyYAML==6.0.2
qdrant-client==1.13.2
regex==2024.11.6
requests==2.32.3
requests-toolbelt==1.0.0
rouge_score==0.1.2
safetensors==0.5.3
scikit-learn==1.7.2
scipy==1.15.3
sentence-transformers==5.3.0
setfit==1.1.3
setuptools==75.8.2
six==1.17.0
sniffio==1.3.1
SQLAlchemy==2.0.38
sympy==1.13.1
tenacity==9.0.0
threadpoolctl==3.6.0
tokenizers==0.21.1
torch==2.6.0
tqdm==4.67.1
transformers==4.51.1
typing_extensions==4.12.2
typing-inspect==0.9.0
tzdata==2025.1
urllib3==2.3.0
wheel==0.45.1
xxhash==3.6.0
yarl==1.18.3
zstandard==0.23.0
```

---

## Dependency Inventory: `requirements-advancedragenv.txt`

```text
aiohappyeyeballs==2.6.2
aiohttp==3.13.5
aiosignal==1.4.0
aiosqlite==0.22.1
annotated-doc==0.0.4
annotated-types==0.7.0
anyio==4.13.0
async-timeout==5.0.1
attrs==26.1.0
banks==2.4.2
certifi==2026.5.20
charset-normalizer==3.4.7
click==8.4.1
colorama==0.4.6
contourpy==1.3.2
cycler==0.12.1
dataclasses-json==0.6.7
Deprecated==1.3.1
dirtyjson==1.0.8
distro==1.9.0
einops==0.8.2
exceptiongroup==1.3.1
filelock==3.29.0
filetype==1.2.0
fonttools==4.63.0
frozenlist==1.8.0
fsspec==2026.4.0
greenlet==3.5.1
griffe==2.0.2
griffecli==2.0.2
griffelib==2.0.2
grpcio==1.81.0
h11==0.16.0
h2==4.3.0
hf-xet==1.5.0
hpack==4.1.0
httpcore==1.0.9
httpx==0.28.1
huggingface_hub==1.17.0
hyperframe==6.1.0
idna==3.17
Jinja2==3.1.6
jiter==0.15.0
joblib==1.5.3
kiwisolver==1.5.0
llama-index==0.14.22
llama-index-core==0.14.22
llama-index-embeddings-huggingface==0.7.0
llama-index-embeddings-openai==0.6.0
llama-index-instrumentation==0.5.0
llama-index-llms-ollama==0.10.1
llama-index-llms-openai==0.7.9
llama-index-vector-stores-qdrant==0.10.1
llama-index-workflows==2.20.0
markdown-it-py==4.2.0
MarkupSafe==3.0.3
marshmallow==3.26.2
matplotlib==3.10.9
mdurl==0.1.2
mpmath==1.3.0
multidict==6.7.1
mypy_extensions==1.1.0
nest-asyncio==1.6.0
networkx==3.4.2
nltk==3.9.4
numpy==2.2.6
ollama==0.6.2
openai==2.38.0
packaging==26.2
pandas==2.3.3
pandas-flavor==0.8.1
patsy==1.0.2
pillow==12.2.0
pingouin==0.6.1
pip==26.1.2
platformdirs==4.10.0
portalocker==3.2.0
propcache==0.5.2
protobuf==7.35.0
pydantic==2.13.4
pydantic_core==2.46.4
Pygments==2.20.0
pyparsing==3.3.2
python-dateutil==2.9.0.post0
pytz==2026.2
pywin32==311
PyYAML==6.0.3
qdrant-client==1.18.0
regex==2026.5.9
requests==2.34.2
rich==15.0.0
safetensors==0.7.0
scikit-learn==1.7.2
scipy==1.15.3
seaborn==0.13.2
sentence-transformers==5.5.1
setuptools==81.0.0
shellingham==1.5.4
six==1.17.0
sniffio==1.3.1
SQLAlchemy==2.0.50
statsmodels==0.14.6
sympy==1.14.0
tabulate==0.10.0
tenacity==9.1.4
threadpoolctl==3.6.0
tiktoken==0.13.0
tinytag==2.2.1
tokenizers==0.22.2
torch==2.12.0
tqdm==4.67.3
transformers==5.9.0
typer==0.25.1
typing_extensions==4.15.0
typing-inspect==0.9.0
typing-inspection==0.4.2
tzdata==2026.2
urllib3==2.7.0
wheel==0.47.0
wrapt==2.2.1
xarray==2025.6.1
yarl==1.24.2
```
