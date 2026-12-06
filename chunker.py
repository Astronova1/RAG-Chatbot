import pathlib
import re
import tiktoken
from docling.document_converter import DocumentConverter
from docling_core.transforms.chunker import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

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
    #print(chunker.contextualize(chunk=chunk))
    chunks = chunks + [chunker.contextualize(chunk=chunk)]
    token_count = tokenizer.count_tokens(chunks)
    #print("----")
    #print()
