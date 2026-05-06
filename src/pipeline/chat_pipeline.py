import os
import re
import requests
from dotenv import load_dotenv

from src.components.retriever import search_relevant_chunks


load_dotenv()

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "phi3:mini")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

FALLBACK = "I could not find this information in the available knowledge base."

conversation_memory = []


def ask_ollama(prompt: str):
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0,
            "top_p": 0.2
        }
    }

    response = requests.post(OLLAMA_URL, json=payload, timeout=120)
    response.raise_for_status()

    return response.json().get("response", "").strip()


def ask_gemini(prompt: str):
    if not GEMINI_API_KEY:
        return "Gemini API key is missing. Please add GEMINI_API_KEY to your .env file."

    try:
        from google import genai

        client = genai.Client(api_key=GEMINI_API_KEY)

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config={
                "temperature": 0,
                "top_p": 0.2
            }
        )

        return response.text.strip()

    except Exception as error:
        return f"Gemini error: {str(error)}"


def ask_model(prompt: str, mode: str):
    if mode == "gemini":
        gemini_answer = ask_gemini(prompt)

        quota_errors = [
            "quota",
            "rate limit",
            "429",
            "resource exhausted",
            "too many requests"
        ]

        if any(error_text in gemini_answer.lower() for error_text in quota_errors):
            try:
                ollama_answer = ask_ollama(prompt)
                return ollama_answer + "\n\n[Gemini quota exceeded. Answered using Local Ollama instead.]"
            except Exception as error:
                return f"Gemini quota exceeded and Ollama fallback failed: {str(error)}"

        return gemini_answer

    return ask_ollama(prompt)


def detect_task(question: str):
    q = question.lower()

    if "summarize" in q or "summary" in q:
        return "summarization"

    return "qa"


def is_follow_up_question(question: str):
    q = question.lower().strip()
    words = re.findall(r"\b[a-zA-Z]+\b", q)

    followup_phrases = [
        "it", "its", "they", "them", "their", "this", "that", "those",
        "he", "she", "his", "her",
        "tell me more", "tell me about it", "more details",
        "in more details", "when it", "where is it", "why is it",
        "what about", "how about", "what do they", "what does it",
        "explain more", "more about this"
    ]

    if len(words) <= 7:
        return True

    return any(phrase in q for phrase in followup_phrases)


def get_last_documents():
    for turn in reversed(conversation_memory):
        documents = turn.get("documents")
        if documents:
            return documents
    return []


def get_last_focus_text():
    """
    Dynamic topic tracking.
    No hardcoded topics.
    Uses recent user questions and retrieval queries only.
    """
    recent_items = []

    for turn in conversation_memory[-3:]:
        question = turn.get("question", "")
        retrieval_query = turn.get("retrieval_query", "")

        if question:
            recent_items.append(question)

        if retrieval_query and retrieval_query != question:
            recent_items.append(retrieval_query)

    return " ".join(recent_items).strip()


def build_retrieval_query(question: str):
    """
    Builds a search query without hardcoded topics.
    For follow-up questions, it attaches recent conversation focus.
    """

    if is_follow_up_question(question):
        focus = get_last_focus_text()

        if focus:
            return f"{focus} {question}"

    return question


def build_qa_prompt(question: str, context: str, focus_text: str):
    return f"""
You are a strict knowledge-base chatbot.

Recent conversation focus:
{focus_text}

Rules:
1. Use ONLY the context below.
2. Do NOT use outside knowledge.
3. Do NOT guess.
4. Do NOT invent names, cases, events, dates, places, agencies, examples, or explanations.
5. If the question uses "it", "they", "this", or "that", use the recent conversation focus only to understand the reference.
6. The factual answer must come only from the context.
7. If the answer is not clearly found in the context, reply exactly:
"{FALLBACK}"
8. Keep the answer short and direct.

Context:
{context}

Question:
{question}

Answer:
"""


def build_summary_prompt(question: str, context: str, focus_text: str):
    return f"""
You are a strict knowledge-base chatbot.

Recent conversation focus:
{focus_text}

Task:
Summarize only the information available in the context.

Rules:
1. Use ONLY the context below.
2. Do NOT use outside knowledge.
3. Do NOT add facts that are not present in the context.
4. If the context is not enough, reply exactly:
"{FALLBACK}"

Context:
{context}

User request:
{question}

Summary:
"""


def clean_answer(answer: str):
    answer = answer.strip()

    if not answer:
        return FALLBACK

    answer_lower = answer.lower()

    risky_phrases = [
        "hypothetically",
        "if we assume",
        "one could infer",
        "generally speaking",
        "in general",
        "without direct context",
        "without specific context",
        "real-time information",
        "it could be",
        "it might be",
        "it is possible"
    ]

    for phrase in risky_phrases:
        if phrase in answer_lower:
            return FALLBACK

    return answer


def answer_question(question: str, mode: str = "ollama"):
    task = detect_task(question)

    retrieval_query = build_retrieval_query(question)

    allowed_documents = get_last_documents() if is_follow_up_question(question) else None

    results = search_relevant_chunks(
        retrieval_query,
        top_k=8,
        min_score=0.0,
        allowed_documents=allowed_documents
    )

    if not results and allowed_documents:
        results = search_relevant_chunks(
            retrieval_query,
            top_k=8,
            min_score=0.0,
            allowed_documents=None
        )

    if not results:
        answer = FALLBACK

        conversation_memory.append(
            {
                "text": question,
                "question": question,
                "retrieval_query": retrieval_query,
                "answer": answer,
                "documents": [],
                "mode": mode
            }
        )

        return {
            "answer": answer,
            "sources": [],
            "mode": mode
        }

    context = "\n\n".join([item["text"] for item in results])
    focus_text = get_last_focus_text()

    if task == "summarization":
        prompt = build_summary_prompt(question, context, focus_text)
    else:
        prompt = build_qa_prompt(question, context, focus_text)

    try:
        answer = ask_model(prompt, mode)
        answer = clean_answer(answer)
    except Exception as error:
        answer = f"{mode} error: {str(error)}"

    documents = list({item["document"] for item in results})

    conversation_memory.append(
        {
            "text": question,
            "question": question,
            "retrieval_query": retrieval_query,
            "answer": answer,
            "documents": documents,
            "mode": mode
        }
    )

    sources = [
        {
            "document": item["document"],
            "chunk_id": item["chunk_id"],
            "score": item["score"]
        }
        for item in results
    ]

    return {
        "answer": answer,
        "sources": sources,
        "mode": mode
    }