def split_text(text: str, chunk_size: int = 1000, overlap: int = 150):
    chunks = []
    start = 0
    chunk_id = 1

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "text": chunk
                }
            )
            chunk_id += 1

        start = end - overlap

    return chunks