import json
import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import os


def search( db_data):#query: str, doc_vec, orig_chunks, top_k=10):
    query_vec = model.encode(query, show_progress_bar=True).tolist()
    query_result = db_data.query(
        query_embeddings=[query_vec],
        n_results=10,
    )
    return query_result['documents'][0], query_result['distances'][0], query_result['ids'][0]
    # for i, chunk in enumerate(doc_vec):
    #     similarity = cosine_similarity(query_vec, chunk)
    #     score.append((similarity, i))
    # sorted_result = sorted(score, key=lambda x: x[0], reverse=True)
    # if sorted_result[0][0] < 0.3:
    #     return []
    # return [(similarity, i, orig_chunks[i]) for similarity, i in sorted_result[:top_k]]

def search_chromadb(query: str, top_k=10):
    query_vec = model.encode(query, show_progress_bar=True).tolist()
    query_result = client.get_collection("financial_statements").query(
        query_embeddings=[query_vec],
        n_results=top_k,
    )
    ids = query_result['ids'][0]
    distances = query_result['distances'][0]
    documents = query_result['documents'][0]

    return [(1 - distance, id_, doc) for distance, id_, doc in zip(distances, ids, documents)]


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
    result = []
    for i in sorted_indices[:top_k]:
        if scores[i] < 0.3:  # Filter out low scores
            continue
        score = scores[i]
        chunk = all_docs[i]
        string_id = all_ids[i]
        result.append((score, string_id, chunk))
    return result    #return top k results with their scores, indices, and corresponding chunks


def Reciprocal_Rank_Fusion(query:str, doc_data, top_k=30):
    #cosin_results = search(query, doc_embedding, chunks, top_k)
    chroma_results = search_chromadb(query, all_docs, all_ids, top_k)
    bm25_results = search_bm25(query, top_k)

    rrf_scores = {}

    for rank, (score, ids, chunk) in chroma_results:
        string_id = ids[1]
        rrf_scores[string_id] = rrf_scores.get(string_id, 0) + 1 / (60 + rank + 1)


    for rank,(score, ids, chunk) in enumerate(bm25_results):
        string_id = ids[1]
        rrf_scores[string_id] = rrf_scores.get(string_id, 0) + 1 / (60 + rank + 1)

    sorted_rrf = sorted(rrf_scores.items(), key=lambda x: x[1] , reverse=True)

    final_results = []
    for string_id, score in sorted_rrf[:top_k]:
        text = id_to_doc[string_id]
        final_results.append((score, string_id, text))

    return final_results


model = SentenceTransformer('all-MiniLM-L6-v2')

# if not(os.path.exists("embeddings.npy") and os.path.exists("chunks.json") ):
#     raise FileNotFoundError("Embeddings or chunks file not found. Please run ingest.py first to generate them.")

# doc_embedding = np.load("embeddings.npy", allow_pickle=True)

# with open('chunks.json', 'r', encoding='utf-8') as f:
#     chunks = json.load(f)

client = chromadb.PersistentClient(path="./chromadb")

all_data = client.get_collection("financial_statements").get(include=["embeddings", "documents"])
all_docs = all_data['documents']
all_ids = all_data['ids']

id_to_doc = dict(zip(all_ids, all_docs)) 
#assert all_docs.ndim == 2 and all_docs.shape[1] == model.get_embedding_dimension(), "Embeddings must be a 2D array with the correct embedding dimension."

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
