import numpy as np
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from docling.document_converter import DocumentConverter
from docling_core.transforms.chunker import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer
import json
import os
import chromadb

def save_json(path, data):
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)

source = "FY26_Q3_Consolidated_Financial_Statements.pdf"
#source = "10K-Q4-2026-as-filed.pdf"
doc = DocumentConverter().convert(source).document
model_name = "sentence-transformers/all-MiniLM-L6-v2"
tokenizer = HuggingFaceTokenizer(
    tokenizer = AutoTokenizer.from_pretrained(model_name),
    max_tokens = 512
)
chunker = HybridChunker(tokenizer=tokenizer)
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
chunks = []
for chunk in chunker.chunk(doc):
    chunks = chunks + [chunker.contextualize(chunk=chunk)]
    token_count = tokenizer.count_tokens(chunks)


 
save_json("chunks.json", chunks)

client = chromadb.PersistentClient(path="./chromadb")
collection = client.get_or_create_collection(
    name = "financial statements",
    configuration={
        "embedding_function" : SentenceTransformerEmbeddingFunction(model_name=model_name),
        "hnsw": {
            "space" : "cosine",
            "ef_construction" : 200,
        }
    }
)


doc_embedding = model.encode(chunks, show_progress_bar=True, normalize_embeddings=True)
np.save("embeddings.npy", doc_embedding, allow_pickle=True)