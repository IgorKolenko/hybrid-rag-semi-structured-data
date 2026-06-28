# retriever.py

from qdrant_client import QdrantClient

from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from llama_index.llms.ollama import Ollama

from llama_index.core import Settings, StorageContext

from llama_index.vector_stores.qdrant import QdrantVectorStore

from llama_index.core.indices.vector_store.base import VectorStoreIndex

from llama_index.core.postprocessor import SentenceTransformerRerank


class PostProcessingRetriever:
    """Wraps a Retriever and applies node_postprocessors (e.g. rerankers)."""
    def __init__(self, base_retriever, postprocessors):
        self.base_retriever = base_retriever
        self.postprocessors = postprocessors

    def retrieve(self, query: str):
        # 1. Get the top-k nodes from the base retriever
        nodes = self.base_retriever.retrieve(query)
        # 2. Apply each postprocessor in turn
        for proc in self.postprocessors:
            # SentenceTransformerRerank expects query_str or query_bundle
            nodes = proc.postprocess_nodes(nodes, query_str=query)
        return nodes


def build_retriever_from_existing_qdrant(
    *,
    qdrant_url: str = "http://localhost:6333",
    collection_name: str = "financial-articles-hybrid-fullpayload",
    embed_model_name: str = "nomic-ai/nomic-embed-text-v1",
    sparse_model_name: str = "prithivida/Splade_PP_en_v1",
    llm_model: str = "llama3.1",
    hybrid_alpha: float = 0.5,
    similarity_top_k: int = 10,
    sparse_top_k: int = 10,
    rerank_top_n: int = 5,
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-2-v2",
    llm_temperature: float = 0.3,
    payload_text: "content",
) -> PostProcessingRetriever:
    """
    Returns a retriever that:
      1) queries dense (k=similarity_top_k) + sparse (k=sparse_top_k),
      2) fuses their scores (alpha),
      3) then reranks those candidates with a cross-encoder to return only top rerank_top_n.
    """

    # ——————————————————————————————————————————
    # 1) Configure embedding & LLM for query time
    Settings.embed_model = HuggingFaceEmbedding(
        model_name=embed_model_name,
        trust_remote_code=True,      # allow HF repo code
    )
    Settings.llm = Ollama(model=llm_model, temperature=llm_temperature)

    # ——————————————————————————————————————————
    # 2) Connect to your existing hybrid Qdrant collection
    client = QdrantClient(url=qdrant_url)
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        enable_hybrid=True,
        fastembed_sparse_model=sparse_model_name,
        dense_vector_name="dense",        # match your ingestion
        sparse_vector_name="text-sparse", # match your ingestion
        text_key=payload_text,               # where the raw text lives in your payload
        batch_size=20,
    )

    # ——————————————————————————————————————————
    # 3) Build the base retriever (just retrieval, no reranking)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_vector_store(
        vector_store, storage_context=storage_context
    )
    base_retriever = index.as_retriever(
        similarity_top_k=similarity_top_k,
        sparse_top_k=sparse_top_k,
        vector_store_query_mode="hybrid",
        alpha=hybrid_alpha,
        # no node_postprocessors here
    )

    # ——————————————————————————————————————————
    # 4) Wrap it in our PostProcessingRetriever with a cross-encoder reranker
    reranker = SentenceTransformerRerank(model=rerank_model, top_n=rerank_top_n)
    return PostProcessingRetriever(
        base_retriever=base_retriever,
        postprocessors=[reranker]
    )
