from src.components.chroma_store import search_chroma


def search_relevant_chunks(
    question: str,
    top_k: int = 6,
    min_score: float = 0.0,
    allowed_documents=None
):
    """
    Retrieves relevant chunks from local ChromaDB vector database.

    Parameters:
    question: user query
    top_k: number of chunks to retrieve
    min_score: optional similarity score filter
    allowed_documents: optional list of document names for follow-up questions
    """

    results = search_chroma(
        query=question,
        top_k=top_k,
        allowed_documents=allowed_documents
    )

    if not results:
        return []

    if min_score <= 0:
        return results

    filtered_results = [
        result for result in results
        if result.get("score", 0) >= min_score
    ]

    return filtered_results