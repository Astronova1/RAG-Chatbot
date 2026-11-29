import numpy as np
from sentence_transformers import SentenceTransformer
from chunker import chunks

# with open("Fy26_Q3.md", "r") as f:
#     markdown_text = f.read()
# chunks = chunker_markdown_text(mdtext=markdown_text,
#                                source_name="FY26_Q3_Consolidated_Financial_Statements.pdf",
#                                chunk_size=300)

model = SentenceTransformer('all-MiniLM-L6-v2')
doc_embedding = model.encode(chunks, show_progress_bar=True)
print(doc_embedding.shape)

def search(query: str, doc_vec, orig_chunks, top_k=10):
    query_vec = model.encode(query, show_progress_bar=True)
    score= []
    for i, chunk in enumerate(doc_vec):

        similarity = cosine_similarity(query_vec, chunk)
        score.append((similarity, i))
    sorted_result = sorted(score, key=lambda x: x[0], reverse=True)
    return [(similarity, i, orig_chunks[i]) for similarity, i in sorted_result[:top_k]]


def cosine_similarity(vector_a, vector_b):
    vec_a = np.asarray(vector_a)
    vec_b = np.asarray(vector_b)
    if vec_a.shape != vec_b.shape or vec_a.ndim != 1 or vec_b.ndim != 1:
        raise ValueError("Vectors must be of the same shape for cosine similarity.")
    numerator = np.dot(vec_a, vec_b)
    denominator = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
    similarity = numerator / denominator
    if similarity == max(-1,min(similarity, 1.0)):
        return similarity
    return None

query = input("Enter your query: ")

results = search(query, doc_embedding, chunks, top_k=3)
# for score, index, text in results:
#     print(f"Score: {score:.4f}")
#     print(f"Chunk {index}: {text}")
#     print("---")


if results[0][0] < 0.3:
    print("No relevant information found for the query.")
top_results = "\n\n --- \n\n".join([results[0][2], results[1][2], results[2][2]])
