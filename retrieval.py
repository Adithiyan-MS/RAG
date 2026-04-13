# retrieval.py

import numpy as np
from embeddings import get_embedding

def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def retrieve(query, documents, doc_embeddings, top_k=2):
    query_emb = get_embedding(query)

    scores = []
    for emb in doc_embeddings:
        score = cosine_similarity(query_emb, emb)
        scores.append(score)

    top_indices = np.argsort(scores)[-top_k:][::-1]

    return [documents[i] for i in top_indices]