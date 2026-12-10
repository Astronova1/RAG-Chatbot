import json
import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import os


def search(query: str, doc_vec, orig_chunks, top_k=10):
    query_vec = model.encode(query, show_progress_bar=True).tolist()
    query_result = collection.query(
        query_embeddings=query_vec
    )
    # score = []
    # for i, chunk in enumerate(doc_vec):
    #     similarity = cosine_similarity(query_vec, chunk)
    #     score.append((similarity, i))
    # sorted_result = sorted(score, key=lambda x: x[0], reverse=True)
    # if sorted_result[0][0] < 0.3:
    #     return []
    # return [(similarity, i, orig_chunks[i]) for similarity, i in sorted_result[:top_k]]



def cosine_similarity(vector_a, vector_b):
    vec_a = np.asarray(vector_a)
    vec_b = np.asarray(vector_b)
    if vec_a.shape != vec_b.shape or vec_a.ndim != 1 or vec_b.ndim != 1:
        raise ValueError("Vectors must be of the same shape for cosine similarity.")
    numerator = np.dot(vec_a, vec_b)
    denominator = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
    similarity = numerator / denominator
    if similarity == max(-1, min(similarity, 1.0)):
        return similarity
    return None


def search_bm25(query: str, top_k=10):
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)
    sorted_indices = np.argsort(scores)[::-1]
    return [(scores[i], sorted_indices[i], all_docs[i]) for i in sorted_indices[:top_k]]    #return top k results with their scores, indices, and corresponding chunks


def Reciprocal_Rank_Fusion(query:str, top_k=30):
    cosin_results = search(query, doc_embedding, chunks, top_k)
    bm25_results = search_bm25(query, top_k)

    rrf_scores = {}
    for rank, (score, index, chunk) in enumerate(cosin_results):
        rrf_scores[index] = rrf_scores.get(index, 0) + 1 / (60 + rank + 1)

    for rank, (score, index, chunk) in enumerate(bm25_results):
        rrf_scores[index] = rrf_scores.get(index, 0) + 1 / (60 + rank + 1)

    sorted_rrf = sorted(rrf_scores.items(), key=lambda x: x[1] , reverse=True)

    return [(index, score, chunks[index]) for index, score in sorted_rrf[:top_k]]


model = SentenceTransformer('all-MiniLM-L6-v2')

# if not(os.path.exists("embeddings.npy") and os.path.exists("chunks.json") ):
#     raise FileNotFoundError("Embeddings or chunks file not found. Please run ingest.py first to generate them.")

# doc_embedding = np.load("embeddings.npy", allow_pickle=True)

# with open('chunks.json', 'r', encoding='utf-8') as f:
#     chunks = json.load(f)

client = chromadb.PersistentClient(path="./chromadb")

all_data = client.get_collection("financial_statements").get(include=["embeddings", "documents"])
all_docs = all_data['documents']
assert all_docs.ndim == 2 and all_docs.shape[1] == model.get_embedding_dimension(), "Embeddings must be a 2D array with the correct embedding dimension."

# tokenize the chunks for BM25
tokenized_chunks = [chunks.lower().split() for chunks in all_docs]
bm25 = BM25Okapi(tokenized_chunks)

query = input("Enter your query: ")

results = Reciprocal_Rank_Fusion(query, top_k=30)
top_results = "\n\n " . join([chunks_text for _, _, chunks_text in results])



#results = search(query, doc_embedding, chunks, top_k=3)
# for score, index, text in results:
#     print(f"Score: {score:.4f}")
#     print(f"Chunk {index}: {text}")
#     print("---")



# top_results = "\n\n --- \n\n".join([results[0][2], results[1][2], results[2][2]])
