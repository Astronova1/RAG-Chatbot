import pathlib
import re
import tiktoken

Headers = {
    "OPERATIONS" : "|| Three Months Ended June 27,2026 | Three Months Ended June 29,2025 | Nine Months Ended June 27,2026 | Nine Months Ended June 28,2025 ||",
    "BALANCE" : "|| June 27,2026 | September 27,2025",
    "CASH_FLOW" : "|| Nine Months Ended June 27,2026 | Nine Months Ended June 28,2025"
}

def get_header_type(line: str) -> str:
    for keyword, header in Headers.items():
        if keyword in (line.upper()):
            return header
    return ""

def drop_unnesscary_headerlines(lines):
    i = 0
    while i < len(lines) and (lines[i].startswith("||") or lines[i].startswith("|---|")):
        i += 1
    return lines[i:]

#checks if the metadata and the total chunk size of current and all the rows in the buffer exceed the chunk size, if so it appends the buffer to the chunks list and resets the buffer

def chunker_markdown_text(mdtext: str, source_name: str, chunk_size= 300) -> list[str]: #structure based chunking
    chunks= []
    raw_chunks = re.split(r'(?m)^(?=#)',mdtext)  # Split on lines that start with a '#'
    print("Number of raw chunks:", len(raw_chunks))
    for raw_chunk in raw_chunks:
        if not raw_chunk.strip() or raw_chunk.startswith('**A'):
            continue
        lines = raw_chunk.splitlines()
        cleaned_lines = []
        for line in lines[1:]:
            if line.strip() and not line.startswith('**Apple Inc.**'):
                cleaned_lines.append(line.strip())
        title = lines[0].strip(' *#') if cleaned_lines else "No title found"
        table_text = [l for l in cleaned_lines if l.startswith('|')]
        other_text = [l for l in cleaned_lines if not l.startswith('|')]
        contextual_metadata = f"Source: {source_name}\nTitle: {title}\n" + "\n".join(other_text) + "\n" + "\n" + get_header_type(title) + "\n"
        contextual_metadata = clean_text(contextual_metadata)

        rows = drop_unnesscary_headerlines(table_text)
        buffer = []
        for row in rows:
            row = clean_text(row)
            row_size = count_token(row, "o200k_base")
            test_chunk = contextual_metadata + "\n".join(buffer + [row])
            token_count = count_token(test_chunk, "o200k_base")
            print(token_count)
            if buffer and token_count > chunk_size:
                chunks.append(contextual_metadata + "\n".join(buffer))
                buffer = []
            buffer.append(row)
        chunks.append(contextual_metadata + "\n".join(buffer))
        print(chunks)
    return chunks

def count_token(text: str, model_name: str) -> int:  #get the number of tokens in a text string for a given model
    encoding = tiktoken.get_encoding(model_name)
    num_tokens = len(encoding.encode(text))
    return num_tokens

def clean_text(text: str) -> str:
    text = text.replace('<br>', '')
    text = re.sub(r'(\*\*\s*)<br>(\s*\*\*)', '', text)
    #text = re.sub(r'\|\*\*', '', text)
    text = re.sub(r'<sup>.*?</sup>', '', text)
    return text

chunker_markdown_text(pathlib.Path("Fy26_Q3.md").read_text(), "FY26_Q3_Consolidated_Financial_Statements.pdf")