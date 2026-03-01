# locomo_orchestrator.py
# Orchestrates ONE retriever per question on the LoCoMo dataset using the same
# router pattern as new_runner.py (LongMemEval). Results include Recall@K/NDCG@K.

from __future__ import annotations
import os, re, json, math, logging, warnings
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from collections import defaultdict
from datetime import datetime

# -----------------------
# Project imports
# -----------------------
from dataloader import CustomData

# Reuse your friend's orchestrator (prompt + strict two-key JSON router)
from new_orchestrator import (
    _load_selection_guide,            # loads policy/rubric/few-shots JSON
    llm_select_retriever_two_key,     # builds prompt + selects ONE retriever
)

# -----------------------
# Retrieval stack
# -----------------------
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import SVMRetriever
from langchain_classic.retrievers.time_weighted_retriever import TimeWeightedVectorStoreRetriever

# Quiet noisy libs
os.environ["LANGCHAIN_VERBOSE"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
logging.getLogger("langchain").setLevel(logging.ERROR)
logging.getLogger("langchain_core").setLevel(logging.ERROR)
logging.getLogger("langchain_community").setLevel(logging.ERROR)
logging.getLogger("langchain_classic").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=DeprecationWarning)


# =========================
# Config
# =========================
DATA_LOCOMO_PATH = "data/locomo10.json"   # LoCoMo input
GUIDE_PATH       = "improved_training_guide.json"  # your routing policy JSON
LIMIT_Q: Optional[int] = None  # None = all questions; or set an int cap
K = 5                            # Top-k for metrics and retrieval output

OUT_JSON = "locomo_orchestrator_results.json"


# =========================
# Gemini LLM for orchestration (optional)
# =========================
def llm_fn_ollama(prompt: str) -> str:
    """
    Calls a local Ollama server running Llama 3.1 8B Instruct and returns STRICT JSON:
      {"retriever":"<bm25|tfidf|svm|faiss|time_weighted>", "CoT reasoning":"<<=18 words>"}
    Falls back to TF-IDF if anything fails.
    """
    import json as _json
    import os

    # We’ll use the HTTP API. Requires: `pip install requests`
    try:
        import requests
    except Exception:
        return _json.dumps({
            "retriever": "tfidf",
            "CoT reasoning": "requests not installed; defaulting to TF-IDF."
        }, ensure_ascii=False)

    base_url = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    # Adjust to whatever tag you pulled in Ollama, e.g.:
    # ollama pull llama3.1:8b or llama3.1-8b-instruct
    model_name = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")  # change if your tag is different

    try:
        # Ollama chat API
        payload = {
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "stream": False
        }

        resp = requests.post(f"{base_url}/api/chat", json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()

        # Standard Ollama chat response: { "message": { "content": "..." }, ... }
        raw = (data.get("message", {}) or {}).get("content", "") or ""
        raw = raw.strip()

        if raw:
            # raw SHOULD already be a JSON string like:
            # {"retriever":"bm25","CoT reasoning":"..."}
            return raw

        # If the model somehow returns empty content, fall back
        return _json.dumps({
            "retriever": "tfidf",
            "CoT reasoning": "Ollama returned empty content; defaulting to TF-IDF."
        }, ensure_ascii=False)

    except Exception as e:
        # Any network / API / parsing failure → safe fallback
        return _json.dumps({
            "retriever": "tfidf",
            "CoT reasoning": f"Ollama call failed ({type(e).__name__}); defaulting to TF-IDF."
        }, ensure_ascii=False)



# =========================
# Text + timestamp utils
# =========================
def preprocess(text: str) -> List[str]:
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return [w for w in text.split() if w]

def _parse_timestamp_locomo(ts: str) -> datetime:
    """
    LoCoMo timestamps vary. Try common forms; fall back to a fixed baseline.
    Examples seen in codepaths: "YYYY/MM/DD", or "YYYY/MM/DD , HH:MM", or free text.
    """
    if not ts:
        return datetime(2000, 1, 1, 0, 0)
    ts = ts.strip()
    # Try "YYYY/MM/DD , HH:MM"
    try:
        if "," in ts:
            date_part, time_part = [x.strip() for x in ts.split(",", 1)]
            dt0 = datetime.strptime(date_part, "%Y/%m/%d")
            hhmm = re.findall(r"\b(\d{1,2}):(\d{2})\b", time_part)
            if hhmm:
                hh, mm = map(int, hhmm[0])
                return dt0.replace(hour=hh, minute=mm)
            return dt0
    except Exception:
        pass
    # Try "YYYY/MM/DD"
    try:
        return datetime.strptime(ts[:10], "%Y/%m/%d")
    except Exception:
        return datetime(2000, 1, 1, 0, 0)


# =========================
# Index building (per conversation or per question-docs)
# =========================
_EMB = None
def _embeddings():
    global _EMB
    if _EMB is None:
        print("Loading sentence-transformers/all-MiniLM-L6-v2 embeddings...", flush=True)
        _EMB = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return _EMB

def build_indexes_for_question(question_docs: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not question_docs:
        return None

    texts = [d["text"] for d in question_docs]

    # BM25
    bm25 = BM25Okapi([preprocess(t) for t in texts])

    # TF-IDF
    tfidf_vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf_vectorizer.fit_transform(texts)

    # Wrap docs for LC retrievers (SVM, FAISS, time-weighted)
    lc_docs = []
    for i, doc in enumerate(question_docs):
        ts = doc.get("timestamp", "")
        last = _parse_timestamp_locomo(ts)
        lc_docs.append(Document(
            page_content=doc["text"],
            metadata={
                "buffer_idx": i,
                "dia_id": doc.get("dia_id",""),
                "conversation_id": doc.get("conversation_id",""),
                "timestamp": ts,
                "last_accessed_at": last,
                "original_dict": doc
            }
        ))

    emb = _embeddings()
    svm_retriever = SVMRetriever.from_texts(texts, emb) if texts else None

    if lc_docs:
        vectorstore = FAISS.from_documents(lc_docs, emb)
        time_weighted = TimeWeightedVectorStoreRetriever(
            vectorstore=vectorstore,
            memory_stream=lc_docs,
            search_kwargs={"k": min(50, len(lc_docs))}
        )
    else:
        vectorstore, time_weighted = None, None

    return {
        "bm25": bm25,
        "tfidf_vectorizer": tfidf_vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "svm_retriever": svm_retriever,
        "vectorstore": vectorstore,
        "time_weighted_retriever": time_weighted,
        "question_docs": question_docs
    }


# =========================
# Retrieval runners
# =========================
def r_bm25(q: str, k: int, idx: Dict[str, Any]) -> List[Dict[str, Any]]:
    scores = idx["bm25"].get_scores(preprocess(q))
    order = (-scores).argsort()[:k]
    return [idx["question_docs"][i] for i in order]

def r_tfidf(q: str, k: int, idx: Dict[str, Any]) -> List[Dict[str, Any]]:
    v = idx["tfidf_vectorizer"].transform([q])
    scores = cosine_similarity(v, idx["tfidf_matrix"])[0]
    order = scores.argsort()[::-1][:k]
    return [idx["question_docs"][i] for i in order]

def r_svm(q: str, k: int, idx: Dict[str, Any]) -> List[Dict[str, Any]]:
    docs = idx["svm_retriever"].invoke(q)[:k]
    map_by_text = {d["text"]: d for d in idx["question_docs"]}
    out = []
    for d in docs:
        pc = getattr(d, "page_content", "")
        out.append(map_by_text.get(pc, {"text": pc}))
    return out

def r_faiss(q: str, k: int, idx: Dict[str, Any]) -> List[Dict[str, Any]]:
    res = idx["vectorstore"].similarity_search_with_score(q, k=k)
    return [doc.metadata.get("original_dict", {}) for doc, _ in res]

def r_time(q: str, k: int, idx: Dict[str, Any]) -> List[Dict[str, Any]]:
    docs = idx["time_weighted_retriever"].invoke(q)[:k]
    return [d.metadata.get("original_dict", {}) for d in docs]

RUN_MAP = {
    "bm25": r_bm25,
    "tfidf": r_tfidf,
    "svm": r_svm,
    "faiss": r_faiss,
    "time_weighted": r_time
}


# =========================
# Metrics (LoCoMo uses Dia IDs as evidence)
# =========================
def recall_at_k(retrieved_ids: List[str], relevant_ids: set, k: int = 5) -> float:
    if not relevant_ids:
        return 0.0
    top = set((retrieved_ids or [])[:k])
    return len(top & set(relevant_ids)) / float(len(relevant_ids))

def ndcg_at_k(retrieved_ids: List[str], relevant_ids: set, k: int = 5) -> float:
    if not relevant_ids:
        return 0.0
    dcg = 0.0; seen = set()
    for i, sid in enumerate((retrieved_ids or [])[:k], start=1):
        rel = 1 if (sid in relevant_ids and sid not in seen) else 0
        if rel:
            seen.add(sid)
            dcg += (2**rel - 1) / math.log2(i + 1)
    idcg = sum((2**1 - 1) / math.log2(i + 1) for i in range(1, min(k, len(relevant_ids)) + 1))
    return (dcg / idcg) if idcg else 0.0


# =========================
# Helpers to build LoCoMo documents + per-question doc sets
# =========================
def build_locomo_documents(locomo_processed: Dict[str, List[Dict[str, Any]]]) -> Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    """
    Turn LoCoMo dialogues into flat 'documents' and also provide a mapping from
    conversation_id -> list of documents (so each question can search its own convo).
    Each document carries: text, timestamp, dia_id, conversation_id.
    """
    documents: List[Dict[str, Any]] = []
    conv2docs: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for collection_key, dialogues in locomo_processed.items():
        conv_id = collection_key.split("_")[-1]
        for d in dialogues:
            doc = {
                "text": d.get("text", ""),
                "timestamp": d.get("timestamp", ""),
                "dia_id": d.get("dia_id", ""),
                "conversation_id": conv_id,
                "speaker": d.get("speaker", "")
            }
            # You can choose to keep only user messages; here we include all turns to maximize recall:
            documents.append(doc)
            conv2docs[conv_id].append(doc)

    return documents, conv2docs

def get_relevant_dia_ids(qentry: Dict[str, Any]) -> set:
    # LoCoMo QA uses dialog-level evidence Dia IDs
    ids = qentry.get("evidence_ids") or []
    ids = [s for s in ids if isinstance(s, str) and s.strip()]
    return set(ids)


# =========================
# Main
# =========================
def main():
    # 1) Load selection guide (policy, rubric, few-shots)
    guide = _load_selection_guide(GUIDE_PATH)

    # 2) Load LoCoMo data
    print("Loading LoCoMo data...", flush=True)
    data = CustomData(path_locomo=DATA_LOCOMO_PATH, path_longmem_eval=None)
    locomo_processed = data.process_locomo()
    locomo_qa = data.load_source_qa_locomo()
    print(f"Conversations: {len(locomo_processed)}", flush=True)

    # 3) Build documents + mapping for LoCoMo
    print("Creating documents from LoCoMo dialogues...", flush=True)
    documents, conv2docs = build_locomo_documents(locomo_processed)
    print(f"Created {len(documents)} documents", flush=True)

    # 4) Prepare QA (optional limit)
    if LIMIT_Q is not None:
        qa = {}
        count = 0
        for conv_id, qlist in locomo_qa.items():
            for q in qlist:
                if count >= LIMIT_Q: break
                qa.setdefault(conv_id, []).append(q)
                count += 1
            if count >= LIMIT_Q: break
        print(f"Limiting to {count} questions")
    else:
        qa = locomo_qa

    # 5) Evaluate with router -> one retriever per question
    recalls, ndcgs = [], []
    rows: List[Dict[str, Any]] = []

    total = sum(len(v) for v in qa.values())
    processed = 0
    print(f"Starting evaluation of {total} LoCoMo questions...\n", flush=True)

    for conv_id, questions in qa.items():
        # Docs to search for all questions in this convo:
        qdocs = conv2docs.get(conv_id, [])
        if not qdocs:
            continue

        # Build per-conversation indexes once (or per question; both are fine).
        idx = build_indexes_for_question(qdocs)
        if idx is None:
            continue

        for qentry in questions:
            gt_dia_ids = get_relevant_dia_ids(qentry)
            if not gt_dia_ids:
                continue

            query = qentry.get("question", "")
            if not query:
                continue

            # --- Ask the router to pick ONE retriever ---
            decision = llm_select_retriever_two_key(
                query=query,
                question_docs=qdocs,
                guide=guide,
                llm_fn=llm_fn_ollama
            )
            chosen = decision["retriever"]
            run = RUN_MAP.get(chosen, r_tfidf)  # safety default

            # --- Run chosen retriever ---
            top_docs = run(query, K, idx)
            top_ids = [d.get("dia_id", "") for d in top_docs]

            rK = recall_at_k(top_ids, gt_dia_ids, k=K)
            nK = ndcg_at_k(top_ids, gt_dia_ids, k=K)
            recalls.append(rK); ndcgs.append(nK)

            rows.append({
                "conversation_id": conv_id,
                "question": query,
                "answer": qentry.get("answer", ""),
                "question_category": qentry.get("category", ""),
                "evidence_dia_ids": list(gt_dia_ids),
                "Retriever": {
                    "Orchestrator": {
                        "decision": decision,
                        f"Top{K}_retrieved_dia_ids": top_ids,
                        f"recall@{K}": rK,
                        f"ndcg@{K}": nK
                    }
                }
            })

            processed += 1
            if processed % 25 == 0:
                avg_r = sum(recalls)/len(recalls) if recalls else 0.0
                avg_n = sum(ndcgs)/len(ndcgs) if ndcgs else 0.0
                print(f"Processed {processed}/{total} | Orchestrator Recall@{K}={avg_r:.4f} NDCG@{K}={avg_n:.4f}",
                      flush=True)

    # 6) Final report
    print(f"\nProcessed {processed}/{total}.", flush=True)
    avg_r = sum(recalls)/len(recalls) if recalls else 0.0
    avg_n = sum(ndcgs)/len(ndcgs) if ndcgs else 0.0
    print("="*54)
    print("FINAL RESULTS — ORCHESTRATOR on LoCoMo")
    print("="*54)
    print(f"Total Questions Evaluated: {processed}")
    print(f"Recall@{K}: {avg_r:.4f}")
    print(f"NDCG@{K} : {avg_n:.4f}")
    print("="*54)

    Path(OUT_JSON).write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved per-question results to {OUT_JSON}")

if __name__ == "__main__":
    main()
