from pathlib import Path

import chromadb


CHROMA_DB_DIR = Path("artifacts/chroma_db")
COLLECTION_NAME = "knowledge_base"


def get_client():
    CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DB_DIR))


def get_collection():
    client = get_client()
    return client.get_or_create_collection(name=COLLECTION_NAME)


def make_chunk_id(document_name: str, chunk_id: int):
    safe_document = "".join(
        char if char.isalnum() else "_"
        for char in document_name
    )
    return f"{safe_document}_{chunk_id}"


def add_chunks_to_chroma(chunk_records):
    if not chunk_records:
        return 0

    collection = get_collection()

    ids = []
    documents = []
    metadatas = []

    for record in chunk_records:
        document_name = record["document"]
        chunk_id = record["chunk_id"]
        text = record["text"]

        ids.append(make_chunk_id(document_name, chunk_id))
        documents.append(text)
        metadatas.append(
            {
                "document": document_name,
                "source": record.get("source", document_name),
                "chunk_id": chunk_id
            }
        )

    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas
    )

    return len(ids)


def search_chroma(query: str, top_k: int = 6, allowed_documents=None):
    collection = get_collection()

    if collection.count() == 0:
        return []

    where_filter = None

    if allowed_documents:
        if len(allowed_documents) == 1:
            where_filter = {"document": allowed_documents[0]}
        else:
            where_filter = {"document": {"$in": allowed_documents}}

    result = collection.query(
        query_texts=[query],
        n_results=top_k,
        where=where_filter
    )

    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]

    results = []

    for text, metadata, distance in zip(documents, metadatas, distances):
        similarity_score = round(1 - float(distance), 4)

        results.append(
            {
                "document": metadata.get("document", "Unknown"),
                "chunk_id": metadata.get("chunk_id", "N/A"),
                "source": metadata.get("source", ""),
                "text": text,
                "score": similarity_score
            }
        )

    return results


def get_chroma_count():
    collection = get_collection()
    return collection.count()


def get_chroma_sources():
    collection = get_collection()

    if collection.count() == 0:
        return []

    data = collection.get(include=["metadatas"])
    metadatas = data.get("metadatas", [])

    sources = []

    for metadata in metadatas:
        document = metadata.get("document")
        if document and document not in sources:
            sources.append(document)

    return sources


def clear_chroma():
    collection = get_collection()

    if collection.count() == 0:
        return

    data = collection.get()
    ids = data.get("ids", [])

    if ids:
        collection.delete(ids=ids)