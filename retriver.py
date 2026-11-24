from sentence_transformers import SentenceTransformer
from chunker import chunker_markdown_text

with open("Fy26_Q3.md", "r") as f:
    markdown_text = f.read()
chunks = chunker_markdown_text(mdtext=markdown_text,
                               source_name="FY26_Q3_Consolidated_Financial_Statements.pdf",
                               chunk_size=300)

model = SentenceTransformer('all-MiniLM-L6-v2')
doc_embedding = model.encode(chunks, show_progress_bar=True)
print(doc_embedding.shape)