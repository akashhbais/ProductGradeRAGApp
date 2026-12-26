from fastembed import SparseTextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from functools import lru_cache
from qdrant_client import QdrantClient, models


@lru_cache(maxsize=1)
def bm25():
    return SparseTextEmbedding("Qdrant/bm25")


@lru_cache(maxsize=1)
def reranker():
    return TextCrossEncoder("Xenova/ms-marco-MiniLM-L-6-v2")


def to_sparse(embedding) -> models.SparseVector:
    return models.SparseVector(indices=embedding.indices.tolist(), values=embedding.values.tolist())


class QdrantStorage:
    def __init__(self, url="http://localhost:6333", collection="docs_hybrid", dim=3072):
        self.client = QdrantClient(url=url, timeout=30)
        self.collection = collection
        if not self.client.collection_exists(collection):
            self.client.create_collection(
                collection_name=collection,
                vectors_config={"dense": models.VectorParams(size=dim, distance=models.Distance.COSINE)},
                sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
            )

    def upsert(self, ids, vectors, payloads):
        sparse = list(bm25().embed([p["text"] for p in payloads]))
        points = [
            models.PointStruct(id=i, vector={"dense": d, "bm25": to_sparse(s)}, payload=p)
            for i, d, s, p in zip(ids, vectors, sparse, payloads)
        ]
        for start in range(0, len(points), 100):
            self.client.upsert(self.collection, points=points[start:start + 100])

    def search(self, question: str, query_vector, top_k: int = 5, mode: str = "rerank"):
        """mode: 'dense', 'hybrid' or 'rerank' (hybrid followed by a cross-encoder)."""
        limit = max(20, top_k) if mode == "rerank" else top_k
        if mode == "dense":
            query = {"query": query_vector, "using": "dense"}
        else:
            sparse = to_sparse(next(iter(bm25().query_embed(question))))
            query = {
                "prefetch": [
                    models.Prefetch(query=query_vector, using="dense", limit=20),
                    models.Prefetch(query=sparse, using="bm25", limit=20),
                ],
                "query": models.FusionQuery(fusion=models.Fusion.RRF),
            }
        points = self.client.query_points(self.collection, limit=limit, with_payload=True, **query).points
        hits = [p.payload for p in points]

        if mode == "rerank" and hits:
            scores = list(reranker().rerank(question, [h["text"] for h in hits]))
            ranked = sorted(zip(scores, hits), key=lambda pair: pair[0], reverse=True)
            hits = [h for _, h in ranked]

        hits = hits[:top_k]
        return {
            "contexts": [h["text"] for h in hits],
            "sources": [f"[{n}] {h['source']}, page {h['page']}" for n, h in enumerate(hits, 1)],
        }