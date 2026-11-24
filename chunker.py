import pathlib
import re
import tiktoken
def chunker_markdown_text(mdtext: str, source_name: str, chunk_size= 1000) -> list[str]:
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
        result = '\n'.join(cleaned_lines)
        contextual_metadata = f"Source: {source_name}\nTitle: {title}\n"
        result = contextual_metadata + result
        result = clean_text(result)
        length = count_token(result, "o200k_base")  # Count tokens for the chunk
        if length > chunk_size:
           print(f"Chunk exceeds {chunk_size} tokens, length: {length}. Consider splitting further.")
        print(length)
        print(result)
        chunks.append(result)
    return chunks

def count_token(text: str, model_name: str) -> int:  #get the number of tokens in a text string for a given model
    encoding = tiktoken.get_encoding(model_name)
    num_tokens = len(encoding.encode(text))
    return num_tokens

def clean_text(text: str) -> str:
    text = text.replace('<br>', '')
    text = re.sub(r'(\*\*\s*)<br>(\s*\*\*)', '', text)
    text = re.sub(r'|\s*\*', '', text)
    text = re.sub(r'<sup>.*?</sup>', '', text)
    return text

chunker_markdown_text(pathlib.Path("Fy26_Q3.md").read_text(), "FY26_Q3_Consolidated_Financial_Statements.pdf")