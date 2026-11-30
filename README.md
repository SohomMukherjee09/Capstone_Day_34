# Offline CPU Document Q&A Assistant (RAG) — Capstone Mini-Project

An end-to-end, fully offline **Retrieval-Augmented Generation (RAG)** engineering project built exclusively with open-source models running on CPU. This project demonstrates how to construct a deterministic Document Q&A system from scratch without external vector databases, paid LLM APIs, API keys, or inference-time internet calls.

The system indexes Northwind Robotics' internal employee handbook (`D1`–`D7`), establishes a **Naive Dense Retrieval** baseline, upgrades it into a multi-stage **Advanced Retrieval** pipeline (metadata filtering + multi-query expansion + cross-encoder re-ranking), and evaluates both architectures quantitatively on a gold Q&A dataset using **Recall@k**, **Groundedness**, and **Answer Relevance**.

---

## Table of Contents

1. [Executive Summary & Engineering Philosophy](#1-executive-summary--engineering-philosophy)
2. [Why RAG? The Core Problem Solved](#2-why-rag-the-core-problem-solved)
3. [System Architecture & Data Flow](#3-system-architecture--data-flow)
   - [Naive RAG Pipeline (Baseline)](#naive-rag-pipeline-baseline)
   - [Advanced RAG Pipeline (Upgraded)](#advanced-rag-pipeline-upgraded)
4. [Model Stack & Hardware Specifications](#4-model-stack--hardware-specifications)
5. [Knowledge Base & Gold Dataset Reference](#5-knowledge-base--gold-dataset-reference)
6. [Deep-Dive Walkthrough of Every Pipeline Step](#6-deep-dive-walkthrough-of-every-pipeline-step)
   - [Step 1: Overlapping Sliding-Window Chunking](#step-1-overlapping-sliding-window-chunking)
   - [Step 2: Bi-Encoder Embedding & NumPy Cosine Index](#step-2-bi-encoder-embedding--numpy-cosine-index)
   - [Step 3: Naive Top-k Dense Retrieval](#step-3-naive-top-k-dense-retrieval)
   - [Step 4: Grounded Answer Generation & Hallucination Control](#step-4-grounded-answer-generation--hallucination-control)
   - [Step 5: Metadata Filtering](#step-5-metadata-filtering)
   - [Step 6: Multi-Query Expansion & Cross-Encoder Re-Ranking](#step-6-multi-query-expansion--cross-encoder-re-ranking)
7. [Evaluation Methodology & Mathematical Definitions](#7-evaluation-methodology--mathematical-definitions)
   - [Metric 1: Recall@k (Retrieval Coverage)](#metric-1-recallk-retrieval-coverage)
   - [Metric 2: Groundedness / Faithfulness (Hallucination Detection)](#metric-2-groundedness--faithfulness-hallucination-detection)
   - [Metric 3: Answer Relevance (End-to-End Quality)](#metric-3-answer-relevance-end-to-end-quality)
8. [Naive vs. Advanced Engineering Analysis](#8-naive-vs-advanced-engineering-analysis)
9. [Installation & Execution Instructions](#9-installation--execution-instructions)
10. [Troubleshooting & Strict Offline Mode](#10-troubleshooting--strict-offline-mode)
11. [Production Scaling Roadmap](#11-production-scaling-roadmap)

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
