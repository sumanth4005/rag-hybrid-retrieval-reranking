# Retrieval results (44 questions, 18 handbook sections)

| chunking   | retrieval   | rerank   |   chunks |   recall@1 |   recall@3 |   recall@5 |   mrr@10 |   ms/query |
|:-----------|:------------|:---------|---------:|-----------:|-----------:|-----------:|---------:|-----------:|
| fixed      | bm25        | False    |       39 |      0.795 |      0.909 |      0.909 |    0.852 |       0.08 |
| fixed      | bm25        | True     |       39 |      0.818 |      0.932 |      0.977 |    0.885 |       8.76 |
| fixed      | dense       | False    |       39 |      0.864 |      0.955 |      1     |    0.919 |       1.75 |
| fixed      | dense       | True     |       39 |      0.841 |      0.955 |      1     |    0.908 |      10.59 |
| fixed      | hybrid      | False    |       39 |      0.795 |      0.909 |      0.932 |    0.86  |       1.81 |
| fixed      | hybrid      | True     |       39 |      0.841 |      0.955 |      1     |    0.908 |      10.5  |
| sentence   | bm25        | False    |       59 |      0.795 |      0.909 |      0.909 |    0.854 |       0.07 |
| sentence   | bm25        | True     |       59 |      0.841 |      0.932 |      0.955 |    0.895 |       8.85 |
| sentence   | dense       | False    |       59 |      0.909 |      0.977 |      0.977 |    0.943 |       2.12 |
| sentence   | dense       | True     |       59 |      0.864 |      0.977 |      0.977 |    0.92  |      11.1  |
| sentence   | hybrid      | False    |       59 |      0.818 |      0.909 |      0.932 |    0.876 |       2.26 |
| sentence   | hybrid      | True     |       59 |      0.864 |      0.977 |      0.977 |    0.92  |      11.57 |

Best: sentence chunks / dense / rerank=False (recall@1 0.909, MRR 0.943)

## Answer step (best configuration, generator: gemini)

- Answers citing the gold section: 42/44
- Unanswerable questions correctly declined: 6/6
- Answerable questions wrongly declined: 3/44
