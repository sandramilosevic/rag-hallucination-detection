# RAG Hallucination Detection

Research-based project for detecting hallucinations in Retrieval-Augmented Generation (RAG) systems.

## Overview

This project explores hallucination detection in RAG pipelines using Semantic Grounding Index (SGI) and NLI-based evaluation.  
The goal is to measure how well generated responses are grounded in the retrieved context and to identify potentially hallucinated answers.

## Based on Paper

This project is based on:

**Semantic Grounding Index: Geometric Bounds on Context Engagement in RAG Systems**

The paper introduces SGI as a geometric metric for measuring how strongly a response is grounded in context.  
This project builds on that idea and adds NLI as an additional signal for hallucination detection.

## Datasets

The evaluation was performed on the following datasets:

- MedHallu
- HaluEval
- CovidQA
- RAGBench

## Method

The pipeline follows these steps:

1. Load question, context, and answer samples.
2. Compute SGI-based similarity signals.
3. Apply NLI to estimate whether the answer is entailed, contradictory, or unverifiable.
4. Compare predictions against dataset labels.
5. Evaluate performance using standard classification metrics.

## Technologies Used

- Python
- Sentence Transformers
- NLI models
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Jupyter Notebook

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run the notebook step by step to:
- load the datasets,
- compute SGI signals,
- apply NLI,
- evaluate the results.

## License

MIT
