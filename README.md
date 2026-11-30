# Document Q&A Assistant (RAG) — Offline CPU Capstone Mini-Project

A self-contained, end-to-end **Retrieval-Augmented Generation (RAG)** system built exclusively with open-source models running on CPU. No external vector databases, hosted LLM APIs, API keys, or inference-time network connections are required.

This project implements a complete RAG lifecycle over Northwind Robotics' internal employee handbook (`D1`–`D7`), upgrades a **Naive Dense Retriever** into a multi-stage **Advanced Retriever** (metadata filtering + multi-query expansion + cross-encoder re-ranking), and benchmarks both architectures quantitatively across **Recall@k**, **Groundedness**, and **Answer Relevance**.

---

## Table of Contents

1. [Project Objectives & Engineering Scope](#1-project-objectives--engineering-scope)
2. [System Architecture](#2-system-architecture)
3. [Model Stack & Resource Footprint](#3-model-stack--resource-footprint)
4. [Repository Structure](#4-repository-structure)
5. [Knowledge Base Schema](#5-knowledge-base-schema)
6. [Step-by-Step Pipeline Breakdown](#6-step-by-step-pipeline-breakdown)
   - [Step 1: Overlapping Sliding-Window Chunking](#step-1-overlapping-sliding-window-chunking)
   - [Step 2: Bi-Encoder Embedding & NumPy Cosine Index](#step-2-bi-encoder-embedding--numpy-cosine-index)
   - [Step 3: Naive Top-k Dense Retrieval](#step-3-naive-top-k-dense-retrieval)
   - [Step 4: Strictly Grounded Answer Generation](#step-4-strictly-grounded-answer-generation)
   - [Step 5: Metadata Filtering](#step-5-metadata-filtering)
   - [Step 6: Multi-Query Expansion & Cross-Encoder Re-Ranking](#step-6-multi-query-expansion--cross-encoder-re-ranking)
7. [Evaluation Framework & Gold Dataset](#7-evaluation-framework--gold-dataset)
8. [Naive vs. Advanced Trade-Off Analysis](#8-naive-vs-advanced-trade-off-analysis)
9. [Installation & Execution Guide](#9-installation--execution-guide)
10. [Troubleshooting & Offline Caching](#10-troubleshooting--offline-caching)
11. [Future Engineering Roadmap](#11-future-engineering-roadmap)

---

## 1. Project Objectives & Engineering Scope

Modern RAG systems frequently fail in production not because the language model lacks reasoning ability, but because **retrieval quality caps generation quality**: a fact never retrieved can never be truthfully answered, while noisy top-$k$ passages dilute prompt attention and induce hallucinations.

This capstone demonstrates how to engineer, measure, and iterate on a RAG pipeline systematically:

* **Zero External Dependencies at Inference:** Runs 100% locally on CPU using cached Hugging Face weights and in-memory NumPy matrix operations.
* **Controlled Baseline vs. Upgrade:** Establishes a deterministic naive dense retrieval baseline before introducing targeted retrieval upgrades.
* **Quantitative Evaluation:** Replaces subjective "vibe checks" with reproducible offline metrics (**Recall@k**, **Groundedness**, and **Answer Relevance**) computed over a curated gold Q&A set.
* **Hallucination Guardrails:** Enforces strict context-only generation (`"I don't know"` fallback) with greedy decoding (`do_sample=False`).

---

## 2. System Architecture

### Naive RAG Pipeline (Baseline)

```text
[User Query]
     │
     ▼
[all-MiniLM-L6-v2 Bi-Encoder] ──► Query Vector (384-d, L2-normalized)
     │
     ▼
[NumPy Matrix Dot Product]    ──► Cosine Similarity across ALL chunks
     │
     ▼
[Top-k Passage Selection]     ──► Unfiltered context window (k=4)
     │
     ▼
[Prompt Builder + Grounding]  ──► Strict "Answer ONLY from context" template
     │
     ▼
[google/flan-t5-base (CPU)]   ──► Deterministic Grounded Answer
