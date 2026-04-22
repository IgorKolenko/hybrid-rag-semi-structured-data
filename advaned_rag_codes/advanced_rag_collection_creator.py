# hybrid_migration_upload_local.py

from qdrant_client import QdrantClient, models
from importlib.metadata import version
from langchain_ollama import OllamaEmbeddings
from fastembed import SparseTextEmbedding

BATCH_SIZE = 64


def combine_payload(payload: dict) -> str:
    parts = []
    for key, value in payload.items():
        if isinstance(value, list):
            part = f"{key}: " + ", ".join(str(item) for item in value if item)
        else:
            part = f"{key}: {value}"
        parts.append(part)
    return " | ".join(parts)


def scroll_all_points(client, collection_name):
    """Generator to fetch ALL points (fixes your 2000 limit issue)"""
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            limit=256,
            offset=offset,
            with_payload=True
        )

        if not points:
            break

        for pt in points:
            yield pt

        if offset is None:
            break


def create_hybrid_collection(client, collection_name, dense_dim):
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=dense_dim,
                    distance=models.Distance.COSINE
                )
            },
            sparse_vectors_config={
                "text-sparse": models.SparseVectorParams()
            }
        )
        print(f"Created collection '{collection_name}'")


def migrate_collection_hybrid_local(
    old_collection="financial-articles",
    new_collection="financial-articles-hybrid-fullpayload",
    qdrant_host="localhost",
    qdrant_port=6333,
):
    print("qdrant-client version:", version("qdrant-client"))

    client = QdrantClient(host=qdrant_host, port=qdrant_port)

    # ✅ LOCAL EMBEDDERS
    dense_embedder = OllamaEmbeddings(model="nomic-embed-text")
    sparse_embedder = SparseTextEmbedding(model_name="prithivida/Splade_PP_en_v1")

    create_hybrid_collection(client, new_collection, dense_dim=768)

    batch_ids = []
    batch_payloads = []
    batch_dense = []
    batch_sparse = []

    total = 0

    for pt in scroll_all_points(client, old_collection):
        payload = pt.payload or {}
        full_text = combine_payload(payload)

        batch_ids.append(pt.id)
        batch_payloads.append(payload)
        batch_dense.append(full_text)
        batch_sparse.append(full_text)

        if len(batch_ids) >= BATCH_SIZE:
            upload_batch(
                client,
                new_collection,
                batch_ids,
                batch_payloads,
                batch_dense,
                batch_sparse,
                dense_embedder,
                sparse_embedder
            )

            total += len(batch_ids)
            print(f"Uploaded {total} points")

            batch_ids, batch_payloads, batch_dense, batch_sparse = [], [], [], []

    # Upload remaining
    if batch_ids:
        upload_batch(
            client,
            new_collection,
            batch_ids,
            batch_payloads,
            batch_dense,
            batch_sparse,
            dense_embedder,
            sparse_embedder
        )
        total += len(batch_ids)

    print(f"\n✅ Migration complete: {total} points uploaded")


def upload_batch(
    client,
    collection_name,
    ids,
    payloads,
    dense_texts,
    sparse_texts,
    dense_embedder,
    sparse_embedder
):
    # ✅ Compute embeddings locally
    dense_vectors = dense_embedder.embed_documents(dense_texts)

    sparse_vectors = list(sparse_embedder.embed(sparse_texts))

    points = []

    for i in range(len(ids)):
        points.append(
            models.PointStruct(
                id=ids[i],
                payload=payloads[i],
                vector={
                    "dense": dense_vectors[i],
                    "text-sparse": {
                        "indices": sparse_vectors[i].indices.tolist(),
                        "values": sparse_vectors[i].values.tolist(),
                    }
                }
            )
        )

    client.upsert(
        collection_name=collection_name,
        points=points
    )


# ---------------------------
# VARIANTS (your original logic)
# ---------------------------

def migrate_collection_no_content_local():
    def transform(payload):
        return {k: v for k, v in payload.items() if k != "content"}

    migrate_with_transform(
        new_collection="financial-articles-hybrid-no-content",
        transform_fn=transform
    )


def migrate_collection_only_content_local():
    def transform(payload):
        text = payload.get("content", "")
        headline = payload.get("headline", "").lower()
        return payload, f"{headline}: {text}"

    migrate_with_transform(
        new_collection="financial-articles-hybrid-only-content",
        transform_fn=transform,
        custom_text=True
    )


def migrate_with_transform(
    old_collection="financial-articles",
    new_collection="financial-articles-hybrid",
    transform_fn=None,
    custom_text=False
):
    client = QdrantClient(host="localhost", port=6333)

    dense_embedder = OllamaEmbeddings(model="nomic-embed-text")
    sparse_embedder = SparseTextEmbedding(model_name="prithivida/Splade_PP_en_v1")

    create_hybrid_collection(client, new_collection, 768)

    batch_ids, batch_payloads, batch_dense, batch_sparse = [], [], [], []

    for pt in scroll_all_points(client, old_collection):
        payload = pt.payload or {}

        if custom_text:
            payload, text = transform_fn(payload)
        else:
            payload = transform_fn(payload)
            text = combine_payload(payload)

        batch_ids.append(pt.id)
        batch_payloads.append(payload)
        batch_dense.append(text)
        batch_sparse.append(text)

        if len(batch_ids) >= BATCH_SIZE:
            upload_batch(
                client,
                new_collection,
                batch_ids,
                batch_payloads,
                batch_dense,
                batch_sparse,
                dense_embedder,
                sparse_embedder
            )
            batch_ids, batch_payloads, batch_dense, batch_sparse = [], [], [], []

    if batch_ids:
        upload_batch(
            client,
            new_collection,
            batch_ids,
            batch_payloads,
            batch_dense,
            batch_sparse,
            dense_embedder,
            sparse_embedder
        )

    print(f"✅ Done: {new_collection}")


# ---------------------------

if __name__ == "__main__":
    migrate_collection_hybrid_local()
    migrate_collection_no_content_local()
    migrate_collection_only_content_local()