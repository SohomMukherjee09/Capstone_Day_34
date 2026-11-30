# Offline CPU Document Q&A Assistant (RAG) — Capstone Mini-Project

An end-to-end, fully offline **Retrieval-Augmented Generation (RAG)** engineering project built exclusively with open-source models running on CPU. This project demonstrates how to construct a deterministic Document Q&A system from scratch without external vector databases, paid LLM APIs, API keys, or inference-time internet calls.

The system indexes Northwind Robotics' internal employee handbook (`D1`–`D7`), establishes a **Naive Dense Retrieval** baseline, upgrades it into a multi-stage **Advanced Retrieval** pipeline (metadata filtering + multi-query expansion + cross-encoder re-ranking), and evaluates both architectures quantitatively on a gold Q&A dataset using **Recall@k**, **Groundedness**, and **Answer Relevance**.
---

## 1. Executive Summary & Engineering Philosophy

Most introductory RAG tutorials stop at connecting an embedder to an LLM and printing a single sample answer. In real-world AI engineering, building the pipeline is only half the work—**proving whether an architectural change actually improved system performance** is what separates engineering from a demo.

This capstone implements a complete, reproducible RAG lifecycle around four core principles:

1. **Self-Contained Reproducibility:** All documents (`DOCS`), gold evaluation questions (`GOLD`), random seeds (`RNG = 42`), and decoding parameters (`do_sample=False`) are fixed inside `day34_capstone.ipynb` so any run produces identical, auditable results.
2. **Retrieval Caps Generation:** An LLM cannot synthesize a truthful answer from a document that the retriever failed to surface. Improving top-$k$ precision and recall directly elevates downstream answer faithfulness.
3. **Bi-Encoder Speed vs. Cross-Encoder Precision:** Combines fast vector dot-product candidate generation (`all-MiniLM-L6-v2`) with expensive, high-accuracy token-level cross-attention re-ranking (`ms-marco-MiniLM-L-6-v2`).
4. **Offline Metric-Driven Iteration:** Evaluates every stage automatically using dense cosine similarity metrics rather than paid LLM judges or manual inspection.

---

## 2. Why RAG? The Core Problem Solved

Pretrained language models store general world knowledge inside their weights, but they have **zero knowledge of private, proprietary, or newly updated documents** (such as a company's internal PTO carryover rules or expense limits). Asking a standalone LLM about internal company policies forces it to guess—producing confident hallucinations.

**Retrieval-Augmented Generation (RAG)** solves this by separating **knowledge storage** from **language reasoning**:
* **Knowledge Storage:** Private policies are chunked, embedded into dense vectors, and indexed with structured metadata.
* **Runtime Retrieval:** Given a user question, only the most relevant policy passages are fetched at query time.
* **Grounded Generation:** The LLM is explicitly instructed to answer **strictly from the retrieved passages** and output `"I don't know"` whenever the context lacks the answer.

---

## 3. System Architecture & Data Flow

### Naive RAG Pipeline (Baseline)

The baseline pipeline treats all chunks equally and relies solely on single-query cosine similarity:

```text
[User Question]
       │
       ▼
[Bi-Encoder: all-MiniLM-L6-v2] ───► L2-Normalized Query Vector (384 dims)
       │
       ▼
[NumPy Matrix Dot Product]     ───► Computes cosine similarity against ALL chunks
       │
       ▼
[Top-k Selection (k=4)]        ───► Selects 4 highest-scoring chunks (no domain filter)
       │
       ▼
[Context-Only Prompt Template] ───► Wraps chunks [1]..[4] + strict grounding rules
       │
       ▼
[Generator: google/flan-t5-base] ─► Greedy decoding (do_sample=False) -> Grounded Answer
