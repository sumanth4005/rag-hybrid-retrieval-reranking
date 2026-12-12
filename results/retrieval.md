# Retrieval results (44 questions, 18 handbook sections)

| chunking   | retrieval   | rerank   |   chunks |   recall@1 |   recall@3 |   recall@5 |   mrr@10 |   ms/query |
|:-----------|:------------|:---------|---------:|-----------:|-----------:|-----------:|---------:|-----------:|
| fixed      | bm25        | False    |       39 |      0.795 |      0.909 |      0.909 |    0.852 |       0.03 |
| fixed      | bm25        | True     |       39 |      0.818 |      0.932 |      0.977 |    0.885 |       5.32 |
| fixed      | dense       | False    |       39 |      0.864 |      0.955 |      1     |    0.919 |       1.03 |
| fixed      | dense       | True     |       39 |      0.841 |      0.955 |      1     |    0.908 |       6.93 |
| fixed      | hybrid      | False    |       39 |      0.795 |      0.909 |      0.932 |    0.86  |       1.32 |
| fixed      | hybrid      | True     |       39 |      0.841 |      0.955 |      1     |    0.908 |       7.26 |
| sentence   | bm25        | False    |       59 |      0.795 |      0.909 |      0.909 |    0.854 |       0.06 |
| sentence   | bm25        | True     |       59 |      0.841 |      0.932 |      0.955 |    0.895 |       6.12 |
| sentence   | dense       | False    |       59 |      0.909 |      0.977 |      0.977 |    0.943 |       1.35 |
| sentence   | dense       | True     |       59 |      0.864 |      0.977 |      0.977 |    0.92  |       8.26 |
| sentence   | hybrid      | False    |       59 |      0.818 |      0.909 |      0.932 |    0.876 |       1.46 |
| sentence   | hybrid      | True     |       59 |      0.864 |      0.977 |      0.977 |    0.92  |       6.98 |

Best: sentence chunks / dense / rerank=False (recall@1 0.909, MRR 0.943)

## Answer step (best configuration, offline extractive generator)

- Answers citing the gold section: 35/44
- Unanswerable questions correctly declined: 4/6
- Answerable questions wrongly declined: 3/44
