from onnxruntime.transformers.models.sam2 import sam2_image_onnx_predictor
from sentence_transformers import SentenceTransformer
from chunker import chunker_markdown_text
import numpy as np

with open("Fy26_Q3.md", "r") as f:
    markdown_text = f.read()
chunks = chunker_markdown_text(mdtext=markdown_text,
                               source_name="FY26_Q3_Consolidated_Financial_Statements.pdf",
                               chunk_size=300)

model = SentenceTransformer('all-MiniLM-L6-v2')
doc_embedding = model.encode(chunks, show_progress_bar=True)
print(doc_embedding.shape)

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
