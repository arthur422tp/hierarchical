# Tree-Based Text Retrieval via Hierarchical Clustering in RAG Frameworks

**Application on Taiwanese Regulations**

**English** | [繁體中文](README.zh-TW.md)

Research code accompanying the 2025 master's thesis of **Chia-Heng Yu (余嘉恆)**, Department of Mathematical Sciences, National Chengchi University, and the preprint by Chia-Heng Yu and Yen-Lung Tsai.

[![arXiv](https://img.shields.io/badge/arXiv-2506.13607-b31b1b.svg)](https://arxiv.org/abs/2506.13607)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

- **Preprint:** [arXiv:2506.13607](https://arxiv.org/abs/2506.13607) · [PDF](https://arxiv.org/pdf/2506.13607) · [HTML](https://arxiv.org/html/2506.13607v1)
- **Master's thesis:** [NCCU institutional repository](https://thesis.lib.nccu.edu.tw/thesis/detail/fab3ec3f01eb7bfa55ca585d063646db/) (基於階層式聚類的文本檢索樹於增強式生成系統之應用：以台灣法規為例)

## Research motivation

Fixed-size dense retrieval may omit relevant evidence or introduce excessive context. This work investigates adaptive retrieval granularity by selecting a semantically relevant node in a hierarchical clustering tree and returning its descendant leaf passages.

## Method

1. Encode corpus passages with a pretrained multilingual embedding model.
2. Build a single-linkage agglomerative hierarchical clustering tree using cosine dissimilarity.
3. Search all nodes with breadth-first search for the closest representation to the query embedding.
4. Return descendant leaf passages; refine oversized candidate sets by cosine similarity.
5. Optionally extract key legal issues from a query before retrieval. Use domain-informed prompts for generation.

```mermaid
flowchart LR
    A[Corpus passages] --> B[Embeddings]
    B --> C[Single-linkage tree]
    Q[Query] --> E[Optional query extraction]
    E --> F[Query embedding]
    C --> G[Nearest-node BFS]
    F --> G
    G --> H[Leaf passages]
    H --> I[Conditional filtering]
    I --> J[LLM response]
```

The initial subtree size is adaptive, although the oversized-candidate refinement still uses a top-k parameter. The search scans the tree; it does not guarantee sublinear retrieval.

## Experiments

The paper compares conventional inner-product retrieval (Origin), hierarchical retrieval (Tree), and hierarchical retrieval with query extraction (Tree+QE). The reported setup uses Taiwanese legal texts, corpus chunk size 200 and overlap 40, multilingual-e5-large embeddings and GPT-4o-mini generation. Evaluation uses expert ratings and recall-weighted F-beta (beta = 4).

Published results relative to Origin (Table 2; one-tailed tests):

| Comparison | Mean difference | p-value | Cohen's d |
| --- | ---: | ---: | ---: |
| Tree, total score | +0.416 | 0.027 | 0.458 |
| Tree+QE, total score | +0.432 | 0.022 | 0.484 |
| Tree, expert score | +0.700 | 0.050 | 0.387 |
| Tree+QE, expert score | +0.700 | 0.013 | 0.538 |

These are reported results, not a new replication. See the [paper](https://arxiv.org/html/2506.13607v1) for methodology and limitations.

## Repository layout

```text
src/
  config.py                         Research defaults
  retrieval/
    RAGTree_function.py             Tree construction, search and optional reranker
    generated_function.py          Query extraction and generation prompts
  utils/
    query_retrieval.py              Dense-retrieval baseline (FAISS)
    word_embedding.py               Embeddings
    word_chunking.py                Text chunking
  data_processing/
    data_dealer.py                  Corpus preparation
data/                               Existing texts and prepared embeddings
examples/retrieve.py                Minimal retrieval example
docs/research.md                    Research provenance and limitations
tests/                              Small deterministic smoke tests
```

## Getting started

Use Python 3.10 or 3.11 in a virtual environment.

```bash
git clone https://github.com/arthur422tp/hierarchical.git
cd hierarchical
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m examples.retrieve
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. The first example run downloads embedding weights. Retrieval alone does not require an OpenAI key. Query extraction and generation require a compatible LangChain LLM client.

## Optional reranker (post-publication extension)

The August 2025 reranker is retained, but disabled by default to distinguish it from the original experiments. It operates only when the number of retrieved candidates exceeds MAX_RESULTS.

```bash
RERANKER_ENABLE_IN_PIPELINE=true RERANKER_USE_CROSS_ENCODER=true python -m examples.retrieve
```

Set RERANKER_MODEL_NAME to choose a cross-encoder suitable for the corpus language. If the pipeline is enabled but the cross-encoder is disabled, the optional reranker uses embedding cosine similarity. See [configuration](src/config.py). The example's tiny corpus will not trigger the oversized-candidate branch; this command shows configuration syntax only.

## Research provenance

The repository restores the pre-extension research source from [May 21, 2025](https://github.com/arthur422tp/hierarchical/commit/59b45e3594ec08c456874822c849ace73c2b7f01), with the later BFS implementation and optional reranker from [August 13, 2025](https://github.com/arthur422tp/hierarchical/commit/3b229b81f35c5341298298033f7bf1367b8ad959). The abandoned multi-level index, later packaging and web demo are excluded from this edition; the former state remains in [Git history](https://github.com/arthur422tp/hierarchical/tree/a62787236b763ed2e9fe181f8064b4c802b34b19).

This is research code, not a maintained PyPI product or a verified full reproduction bundle. See [research notes](docs/research.md) and [data notes](data/README.md).

## Citation

```bibtex
@article{yu2025treebased,
  title={Tree-Based Text Retrieval via Hierarchical Clustering in RAG Frameworks: Application on Taiwanese Regulations},
  author={Yu, Chia-Heng and Tsai, Yen-Lung},
  journal={arXiv preprint arXiv:2506.13607},
  year={2025},
  doi={10.48550/arXiv.2506.13607}
}
```

For the degree thesis, cite Chia-Heng Yu (2025), National Chengchi University, using the institutional record above. See [CITATION.cff](CITATION.cff).

## License

Source code: [MIT](LICENSE). Paper and corpus materials may have separate terms. This research is not legal advice.
