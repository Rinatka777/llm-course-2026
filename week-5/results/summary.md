Test questions: 440; passages in the prompt: top 3 after reranking

| Condition | F1 | EM | F1 = 0 |
|---|---:|---:|---:|
| no-retrieval | 22.2 | 11.4 | 245 |
| rag | 71.6 | 58.9 | 75 |
| gold-passage (Week 2, instruct zero-shot) | 77.5 | 60.9 | 45 |

| Recall@k | 1 | 3 | 5 | 10 | 20 |
|---|---:|---:|---:|---:|---:|
| dense | 90.9 | 97.3 | 98.4 | 98.6 | 99.3 |
| reranked | 93.2 | 98.9 | 99.1 | 99.3 | 99.3 |

| RAG subset | n | F1 | EM | F1 = 0 |
|---|---:|---:|---:|---:|
| hit | 435 | 72.5 | 59.5 | 70 |
| miss | 5 | 0.0 | 0.0 | 5 |
| miss_answer_in_context | 1 | 0.0 | 0.0 | 1 |
| miss_answer_not_in_context | 4 | 0.0 | 0.0 | 4 |
| gold_at_position_1 | 410 | 73.3 | 60.2 | 61 |
| gold_at_position_2 | 23 | 64.2 | 52.2 | 7 |
| gold_at_position_3 | 2 | 0.0 | 0.0 | 2 |

RAG vs no retrieval (per question F1): {"rag_better": 306, "rag_worse": 29, "same": 105}
