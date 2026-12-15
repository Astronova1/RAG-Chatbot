import json
import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import os


def search( db_data):#query: str, doc_vec, orig_chunks, top_k=10):
    query_vec = db_data["model"].encode(query, show_progress_bar=True).tolist()
    query_result = db_data.query(
        query_embeddings=[query_vec],
        n_results=10,
    )
    return query_result['documents'][0], query_result['distances'][0], query_result['ids'][0]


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


def search_chromadb(query: str, db_data, top_k=10):
    query_vec = db_data["model"].encode(query, show_progress_bar=True).tolist()
    query_result = db_data["client"].get_collection("financial_statements").query(
        query_embeddings=[query_vec],
        n_results=top_k,
    )
    ids = query_result['ids'][0]
    distances = query_result['distances'][0]
    documents = query_result['documents'][0]

    return [(1 - distance, id_, doc) for distance, id_, doc in zip(distances, ids, documents)]


def search_bm25(query: str, db_data, top_k=10):
    tokenized_query = query.lower().split()
    scores = db_data["bm25"].get_scores(tokenized_query)
    sorted_indices = np.argsort(scores)[::-1]
    result = []
    for i in sorted_indices[:top_k]:
        if scores[i] < 0.3:  # Filter out low scores
            continue
        score = scores[i]
        chunk = db_data["all_docs"][i]
        string_id = db_data["all_ids"][i]      #converts the index to string eg FY26_Chunk_0 for matching with the id in the chromadb collection
        result.append((score, string_id, chunk))
    return result    #return top k results with their scores, , and corresponding chunks


def Reciprocal_Rank_Fusion(query:str, db_data, top_k=30):
    chroma_results = search_chromadb(query, top_k)
    bm25_results = search_bm25(query, top_k)

    rrf_scores = {}

    for rank, (score, ids, chunk) in enumerate(chroma_results):
        string_id = ids
        rrf_scores[string_id] = rrf_scores.get(string_id, 0) + 1 / (60 + rank + 1)


    for rank,(score, chunkid, chunk) in enumerate(bm25_results):
        string_id = chunkid
        rrf_scores[string_id] = rrf_scores.get(string_id, 0) + 1 / (60 + rank + 1)

    sorted_rrf = sorted(rrf_scores.items(), key=lambda x: x[1] , reverse=True)
    final_results = []
    for string_id, score in sorted_rrf[:top_k]:
        text = db_data["id_to_doc"][string_id]
        final_results.append((score, string_id, text))

    return final_results

def load_resources():
    client = chromadb.PersistentClient(path="./chromadb")

    all_data = client.get_collection("financial_statements").get(include=["embeddings", "documents"])
    all_docs = all_data['documents']
    all_ids = all_data['ids']

    id_to_doc = dict(zip(all_ids, all_docs)) 

    tokenized_chunks = [chunks.lower().split() for chunks in all_docs]
    bm25 = BM25Okapi(tokenized_chunks)

    model = SentenceTransformer('all-MiniLM-L6-v2')

    return {
        "model": model,
        "bm25": bm25,
        "all_docs": all_docs,
        "all_ids": all_ids,
        "id_to_doc": id_to_doc,
        "collection": all_data,
        "client": client
    }


# if not(os.path.exists("embeddings.npy") and os.path.exists("chunks.json") ):
#     raise FileNotFoundError("Embeddings or chunks file not found. Please run ingest.py first to generate them.")

# doc_embedding = np.load("embeddings.npy", allow_pickle=True)

# with open('chunks.json', 'r', encoding='utf-8') as f:
#     chunks = json.load(f)

if __name__ == "__main__":    # This block will only execute if the script is run directly, not when imported as a module as the input query will come from user input in the terminal and not from the streamlit app
    db_data = load_resources()
    query = input("Enter your query: ")

results = Reciprocal_Rank_Fusion(query, load_resources(), 30)
top_results = "\n\n " . join([chunks_text for _, _, chunks_text in results])



#results = search(query, doc_embedding, chunks, top_k=3)
# for score, index, text in results:
#     print(f"Score: {score:.4f}")
#     print(f"Chunk {index}: {text}")
#     print("---")



# top_results = "\n\n --- \n\n".join([results[0][2], results[1][2], results[2][2]])
