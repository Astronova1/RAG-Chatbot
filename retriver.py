import json
import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import os
from flashrank import Ranker,RerankRequest


def search_chromadb(user_query: str, backend, top_k=10):
    query_vec = backend["model"].encode(user_query, show_progress_bar=True).tolist()
    query_result = backend["client"].get_collection("financial_statements").query(
        query_embeddings=[query_vec],
        n_results=top_k,
    )
    ids = query_result['ids'][0]
    distances = query_result['distances'][0]
    documents = query_result['documents'][0]

    return [(1 - distance, id_, doc) for distance, id_, doc in zip(distances, ids, documents)]



def search_bm25(query: str, backend, top_k=10):
    tokenized_query = query.lower().split()
    scores = backend["bm25"].get_scores(tokenized_query)
    sorted_indices = np.argsort(scores)[::-1]
    result = []
    for i in sorted_indices[:top_k]:
        if scores[i] < 0.3:  # Filter out low scores
            continue
        score = scores[i]
        chunk = backend["all_docs"][i]
        string_id = backend["all_ids"][i]      #converts the index to string eg FY26_Chunk_0 for matching with the id in the chromadb collection
        result.append((score, string_id, chunk))
    return result    #return top k results with their scores, , and corresponding chunks



def Reciprocal_Rank_Fusion(user_query:str, backend, top_k=30):
    chroma_results = search_chromadb(user_query, backend, top_k)
    bm25_results = search_bm25(user_query, backend, top_k)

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
        text = backend["id_to_doc"][string_id]
        final_results.append((score, string_id, text))

    return final_results

def flashrank_search(user_query: str,backend, top_k=20):
    rrf_results = Reciprocal_Rank_Fusion(user_query, backend, top_k)
    ranker = Ranker(
        model_name="ms-marco-MiniLM-L-12-v2",
        cache_dir="/temp/flashrank_cache",
        max_length=512
    )
    passages = [{"id":"string_id", "text": text, "meta": {"rrf_score": score}} for score, string_id, text in  rrf_results]
    rerank_request = RerankRequest(query=user_query, passages=passages)
    reranked = ranker.rerank(rerank_request)
    return [(passage["meta"]["rrf_score"], passage["id"], passage["text"]) for passage in reranked[:3]]

def load_resources():
    client = chromadb.PersistentClient(path="./chromadb")

    all_data = client.get_collection("financial_statements").get(include=["embeddings", "documents"])
    all_docs = all_data['documents']
    all_ids = all_data['ids'] or [""]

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

if __name__ == "__main__":    # This block will only execute if the script is run directly, not when imported as a module as the input query will come from user input in the terminal and not from the streamlit app
    db_data = load_resources()
    query = input("Enter your query: ")
