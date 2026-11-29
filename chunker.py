import pathlib
import re
import tiktoken
from docling.document_converter import DocumentConverter
from docling_core.transforms.chunker import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

# Headers = {
#    "FY26 Q3": {"source_file": "FY26_Q3_Consolidated_Financial_Statements.pdf",
#                "fiscal_year": "FY26",
#                "period_end" : "2026-06-31",
#                "quarter": "Q3",
#                "statements" : {
#                    "OPERATIONS":[
#                            {
#                                "raw_label" : "Three Months Ended June 27, 2026",
#                                "key": "2026Q3",
#                                "role": "primary",
#                                "kind": "duration"
#                            },
#                            {
#                                 "raw_label" : "Three Months Ended June 28, 2025",
#                                 "key": "2025Q3",
#                                 "role": "comparative",
#                                 "kind": "duration"
#                            },
#                            {
#                                "raw_label" : "Nine Months Ended June 27, 2026",
#                                "key": "2026YTD",
#                                "role": "primary",
#                                "kind": "duration"
#                            },
#                               {
#                                 "raw_label" : "Nine Months Ended June 28, 2025",
#                                 "key": "2025YTD",
#                                 "role": "comparative",
#                                 "kind": "duration"
#                               }
#                     ],
#                      "BALANCE SHEET":[
#                             {
#                                  "raw_label" : "June 27, 2026",
#                                  "key": "2026Q3",
#                                  "role": "primary",
#                                  "kind": "point_in_time"
#                             },
#                             {
#                                   "raw_label" : "September 27, 2025",
#                                   "key": "2025Q3",
#                                   "role": "comparative",
#                                   "kind": "point_in_time"
#                             }
#                       ],
#                         "CASH FLOWS":[
#                                 {
#                                     "raw_label" : "Nine Months Ended June 27, 2026",
#                                     "key": "2026YTD",
#                                     "role": "primary",
#                                     "kind": "duration"
#                                 },
#                                 {
#                                     "raw_label" : "Nine Months Ended June 28, 2025",
#                                     "key": "2025YTD",
#                                     "role": "comparative",
#                                     "kind": "duration"
#                                 }
#                         ]
#
#
#                    }
#                }
# }
#
# Headers = {
#     "OPERATIONS" : "|| Three Months Ended June 27,2026 | Three Months Ended June 29,2025 | Nine Months Ended June 27,2026 | Nine Months Ended June 28,2025 ||",
#     "BALANCE" : "|| June 27,2026 | September 27,2025",
#     "CASH_FLOW" : "|| Nine Months Ended June 27,2026 | Nine Months Ended June 28,2025"
# }
#
# def get_header_type(line: str) -> str:
#     for keyword, header in Headers.items():
#         if keyword in (line.upper()):
#             return header
#     return ""
#
# def drop_unnesscary_headerlines(lines):
#     i = 0
#     while i < len(lines) and (lines[i].startswith("||") or lines[i].startswith("|---|")):
#         i += 1
#     return lines[i:]
#
# #checks if the metadata and the total chunk size of current and all the rows in the buffer exceed the chunk size, if so it appends the buffer to the chunks list and resets the buffer
#
# def chunker_markdown_text(mdtext: str, source_name: str, chunk_size= 300) -> list[str]: #structure based chunking
#     chunks= []
#     raw_chunks = re.split(r'(?m)^(?=#)',mdtext)  # Split on lines that start with a '#'
#     for raw_chunk in raw_chunks:
#         if not raw_chunk.strip() or raw_chunk.startswith('**A'):
#             continue
#         lines = raw_chunk.splitlines()
#         cleaned_lines = []
#         for line in lines[1:]:
#             if line.strip() and not line.startswith('**Apple Inc.**'):
#                 cleaned_lines.append(line.strip())
#         title = lines[0].strip(' *#') if cleaned_lines else "No title found"
#         table_text = [l for l in cleaned_lines if l.startswith('|')]
#         other_text = [l for l in cleaned_lines if not l.startswith('|')]
#         contextual_metadata = f"Source: {source_name}\nTitle: {title}\n" + "\n".join(other_text) + "\n" + "\n" + get_header_type(title) + "\n"
#         contextual_metadata = clean_text(contextual_metadata)
#
#         rows = drop_unnesscary_headerlines(table_text)
#         buffer = []
#         for row in rows:
#             row = clean_text(row)
#             row_size = count_token(row, "o200k_base")
#             test_chunk = contextual_metadata + "\n".join(buffer + [row])
#             token_count = count_token(test_chunk, "o200k_base")
#             if buffer and token_count > chunk_size:
#                 chunks.append(contextual_metadata + "\n".join(buffer))
#                 buffer = []
#             buffer.append(row)
#         chunks.append(contextual_metadata + "\n".join(buffer))
#     return chunks
#
# def count_token(text: str, model_name: str) -> int:  #get the number of tokens in a text string for a given model
#     encoding = tiktoken.get_encoding(model_name)
#     num_tokens = len(encoding.encode(text))
#     return num_tokens
#
# def clean_text(text: str) -> str:
#     text = text.replace('<br>', '')
#     text = re.sub(r'(\*\*\s*)<br>(\s*\*\*)', '', text)
#     #text = re.sub(r'\|\*\*', '', text)
#     text = re.sub(r'<sup>.*?</sup>', '', text)
#     return text
#
# chunked = chunker_markdown_text(pathlib.Path("Fy26_Q3.md").read_text(), "FY26_Q3_Consolidated_Financial_Statements.pdf")

source = "FY26_Q3_Consolidated_Financial_Statements.pdf"
doc = DocumentConverter().convert(source).document
model_name = "sentence-transformers/all-MiniLM-L6-v2"
tokenizer = HuggingFaceTokenizer(
    tokenizer = AutoTokenizer.from_pretrained(model_name),
    Max_tokens = 512
)
chunker = HybridChunker(tokenizer=tokenizer)
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
chunks = []
for chunk in chunker.chunk(doc):
    print(chunker.contextualize(chunk=chunk))
    chunks = chunks + [chunker.contextualize(chunk=chunk)]
    print("----")
    print()