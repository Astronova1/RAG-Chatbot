import numpy as np
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from docling.document_converter import DocumentConverter
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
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
tokens_count = []
for chunk in chunker.chunk(doc):
    text = chunker.contextualize(chunk=chunk)
    chunks.append(text)
    token_count = tokenizer.count_tokens(text)
    tokens_count.append(token_count)
 
#save_json("chunks.json", chunks)

client = chromadb.PersistentClient(path="./chromadb")
collection = client.get_or_create_collection(
    name = "financial_statements",
    configuration={
        "embedding_function" : SentenceTransformerEmbeddingFunction(model_name=model_name),
        "hnsw": {
            "space" : "cosine",
            "ef_construction" : 200,
        }
    }
)

doc_embedding = model.encode(chunks, show_progress_bar=True, normalize_embeddings=True)

chunk_ids = [f"{source}chunk_{i}" for i in range(len(chunks))]
meta_data = [ {"source": source, "chunk_index": i ,"Year": 2026, "Company": "Apple"} for i in range(len(chunks))]

collection.upsert(
    ids = chunk_ids,
    documents = chunks,
    embeddings = doc_embedding.tolist(),
    metadatas = meta_data
)

#np.save("embeddings.npy", doc_embedding, allow_pickle=True)
