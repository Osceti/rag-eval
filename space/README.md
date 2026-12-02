---
title: RAG Evaluation Dashboard
emoji: 📊
colorFrom: purple
colorTo: indigo
sdk: static
app_file: index.html
short_description: A RAG system scored 25/25. How much is that worth?
---

# RAG evaluation dashboard

A question-answering system over three TED talks (Joshua Prager, Joshua Smith, Joy Buolamwini), built for the Albert School × Synchrone × Dataiku competition. It passed all 25 automatic checks. This page asks how much that's worth:

- **Overview:** automatic checks next to a manual read of every answer, 95% intervals on each score, the three answers the checks missed, and a paired test between the retrieval configurations.
- **Questions:** all 25 questions and answers, searchable, with citations and verdicts.
- **Method:** the pipeline, what each check catches and misses, and the limits.

The page is generated from saved results by [rag-eval](https://github.com/Osceti/rag-eval) (`python -m rageval report data/ted_v1/run.json`). It makes no model calls and stores nothing about visitors. Talk transcripts are not included.

School project by Oscar Zinetti, not an official product of any company.
