# Research notes and reproducibility scope

Primary references: [preprint](https://arxiv.org/html/2506.13607v1) and [degree thesis](https://thesis.lib.nccu.edu.tw/thesis/detail/fab3ec3f01eb7bfa55ca585d063646db/).

| Paper setting | Implementation |
| --- | --- |
| Origin (inner product baseline) | src/utils/query_retrieval.py |
| Tree | src/retrieval/RAGTree_function.py: create_ahc_tree, tree_search |
| Tree+QE | src/retrieval/RAGTree_function.py: extraction_tree_search |
| Query extraction, task-oriented and CoT prompts | src/retrieval/generated_function.py |
| Corpus utilities | src/data_processing/data_dealer.py, src/utils/word_chunking.py |

The historical implementation uses normalized leaf vectors and recursively normalizes a descendant-count-weighted combination of child vectors. This need not be identical to the arithmetic mean of the original leaf vectors described in the paper. BFS examines both internal and leaf nodes. The pre-extension May implementation used a stack (DFS despite the docstring); the August revision uses a queue (BFS), consistent with the paper. The July/August BFS revision is therefore retained. Tie outcomes may differ from DFS.

Corpus chunking in the published experiment is 200/40. Query chunking is separate; examples use the historical 100/40 query settings. The implementation filters candidate sets exceeding 70 to the top 10 for each subquery. The union of subquery results is deduplicated with a set, so final output order is not guaranteed.

## Optional reranker

The later reranker from commit 3b229b81 is preserved as an explicitly optional extension, not a fourth reported experiment. The default retains original similarity-based candidate filtering. The CrossEncoder is loaded lazily; only oversized candidate sets invoke it. Errors in the enabled reranker are surfaced rather than silently substituting a different experimental method. Single-passage and one-dimensional query shape handling has been corrected.

## Reproduction limits

The existing repository contains text snapshots, paired embeddings, the core methods and prompt helpers. It does not contain a verified end-to-end experiment runner, the full expert-rating dataset, exact generation configuration or an original environment lockfile. The requirements file is a compatibility-oriented research environment, not a claim that it exactly matches the experiment. Refer to paper Sections 3–6 and Appendix A for the method, evaluation, limitations and examples.

Run `python -m pytest tests -v` for small synthetic checks. Passing these checks would not establish reproduction of the published metrics.
