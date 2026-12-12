# Retrieval results (44 questions, 18 handbook sections)

| chunking   | retrieval   | rerank   |   chunks |   recall@1 |   recall@3 |   recall@5 |   mrr@10 |   ms/query |
|:-----------|:------------|:---------|---------:|-----------:|-----------:|-----------:|---------:|-----------:|
| fixed      | bm25        | False    |       39 |      0.795 |      0.909 |      0.909 |    0.852 |       0.05 |
| fixed      | bm25        | True     |       39 |      0.818 |      0.932 |      0.977 |    0.885 |       5.22 |
| fixed      | dense       | False    |       39 |      0.864 |      0.955 |      1     |    0.919 |       1.04 |
| fixed      | dense       | True     |       39 |      0.841 |      0.955 |      1     |    0.908 |       6.42 |
| fixed      | hybrid      | False    |       39 |      0.795 |      0.909 |      0.932 |    0.86  |       1.2  |
| fixed      | hybrid      | True     |       39 |      0.841 |      0.955 |      1     |    0.908 |       8.05 |
| sentence   | bm25        | False    |       59 |      0.795 |      0.909 |      0.909 |    0.854 |       0.04 |
| sentence   | bm25        | True     |       59 |      0.841 |      0.932 |      0.955 |    0.895 |       5.46 |
| sentence   | dense       | False    |       59 |      0.909 |      0.977 |      0.977 |    0.943 |       1.13 |
| sentence   | dense       | True     |       59 |      0.864 |      0.977 |      0.977 |    0.92  |       6.57 |
| sentence   | hybrid      | False    |       59 |      0.818 |      0.909 |      0.932 |    0.876 |       1.25 |
| sentence   | hybrid      | True     |       59 |      0.864 |      0.977 |      0.977 |    0.92  |       6.86 |

Best: sentence chunks / dense / rerank=False (recall@1 0.909, MRR 0.943)

## Answer step (best configuration, generator: extractive)

- Answers citing the gold section: 35/44
- Unanswerable questions correctly declined: 4/6
- Answerable questions wrongly declined: 3/44
