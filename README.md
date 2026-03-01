# Hybrid LLM-Based Multi-Retriever Orchestration System

A signal-driven adaptive retrieval framework that dynamically selects the most appropriate retriever for long-term conversational memory tasks using an LLM-based decision layer.

This system addresses the limitations of static retrieval pipelines by introducing intelligent routing across heterogeneous retrievers.

---

## Motivation

No single retriever consistently performs best across all query types.

- Lexical retrievers perform well for keyword-heavy queries.
- Semantic retrievers perform better for paraphrased queries.
- Recency-based retrievers work best for time-sensitive context.

Instead of relying on one fixed retriever, this system dynamically selects the optimal retriever per query.

---

## System Architecture

<h2>Architecture Overview</h2>

<p align="center">
  <img src="documentation/overview.jpeg" width="700"/>
</p>

The system follows a structured decision pipeline:

1. User Query  
2. Signal Extraction  
3. Prompt Builder (uses structured training guide JSON)  
4. LLM-Based Retriever Selector  
5. Retriever Router  
6. Parallel Retriever Pool  
7. Evaluation  

---

## Detailed Retrieval Flow

<h2>System Architecture</h2>

<p align="center">
  <img src="documentation/architecture.jpeg" height="500" width="500"/>
</p>

### Signal Extraction

Structured signals are extracted from the query:

- Temporal cues  
- Query length  
- Quoted segments  
- Structural and linguistic patterns  

These signals guide the routing decision.

---

### LLM-Based Retriever Selection

A structured prompt is constructed using:

- Decision rubric  
- Tie-breaker rules  
- Anti-pattern detection  
- Few-shot examples  

The LLM outputs a structured decision:

```json
{
  "retriever": "FAISS",
  "reasoning": "Semantic similarity required due to paraphrased question."
}
```

This enables transparent and interpretable routing.

---

## Retriever Pool

The system dynamically routes the query to one of:

- **BM25** – Exact phrase matching  
- **TF-IDF** – Lexical overlap scoring  
- **SVM** – Short-pattern classification  
- **FAISS** – Semantic vector similarity  
- **Time-Weighted Retriever** – Recency prioritization  

Each retriever is optimized for specific query characteristics.

---

## Evaluation

Performance is evaluated using:

- Recall@5  
- NDCG@5  

Benchmarked on:

- **LongMemEval**  
- **Locomo**  

---

## Key Results

- Recall@5 = **0.83 on LongMemEval**  
- +18% improvement over single-retriever baseline  
- Adaptive routing consistently outperforms static retrieval systems  

---

## Repository Structure

```
nlp-hybrid-retriever-orchestrator/

├── orchestrator/        # Core orchestration logic
├── data/                # Dataset samples
├── configs/             # Routing and training guide JSON
├── results/             # Evaluation outputs
├── docs/                # Architecture diagrams
├── presentation/        # Project slides
├── requirements.txt
└── README.md
```


---

## Technical Stack

- Python  
- FAISS  
- BM25  
- TF-IDF  
- SVM  
- LLM-based routing  
- LongMemEval Benchmark  
- Locomo Benchmark  

---

## Research Contributions

- Signal-driven retrieval routing  
- Structured LLM decision control  
- Multi-retriever benchmarking  
- Adaptive memory retrieval architecture  

---

## Future Improvements

- Multi-retriever fusion (instead of single routing)  
- Confidence-based ensemble decisions  
- Real-time conversational memory streaming  
- Retrieval + generation joint optimization  

---

## Author

**Nithin Chakravarthi**  
MEng Computer Science – University of Cincinnati  
Former AI/ML Intern @ Mobius Networks  
Former Research Intern @ IERDC  
