# Installation Guide

This project supports two installation paths:

1. Use it as a Python library in your own project.
2. Run the repository demo app locally.

## Library Install

Install from PyPI:

```bash
pip install hierarchical-rag-retrieval
```

Verify the public import surface:

```bash
python -c "from hierarchical_rag import create_ahc_tree, tree_search, WordEmbedding; print('ok')"
```

## Library Usage Example

```python
import numpy as np

from hierarchical_rag import WordEmbedding, create_ahc_tree, tree_search


texts = [
    "Apple contract renewal terms",
    "Land ownership transfer procedure",
    "City planning regulation overview",
]

embedding_model = WordEmbedding()
model = embedding_model.load_model()
vectors = np.asarray(model.encode(texts))

tree_root = create_ahc_tree(vectors, texts)

results = tree_search(
    tree_root,
    "land transfer",
    model,
    chunk_size=100,
    chunk_overlap=20,
)
```

## Local Repository Setup

Clone the repository and install it in editable mode:

```bash
git clone https://github.com/arthur422tp/hierarchical.git
cd hierarchical
pip install -e .[dev,app]
```

That editable install is the expected local-development path for this source-layout project.

## Demo App Setup

The demo app uses the same public `hierarchical_rag` package API.

1. Install the repo locally:

```bash
pip install -e .[dev,app]
```

2. Optionally provide an OpenAI key for the `/query` endpoint:

```bash
set OPENAI_API_KEY=your_openai_api_key
```

3. Start the app:

```bash
python -m uvicorn app.main:app --reload
```

4. Visit [http://localhost:8000](http://localhost:8000).

## Demo Data Layout

Place processed demo files in `data/data_processed/`:

- `my_corpus.pkl`
- `my_corpus_embeddings.pkl`

The `/available-texts` route returns the corpus names where both files exist.

## Verification

Run the supported checks:

```bash
pytest tests/test_public_imports.py tests/test_user_workflow.py tests/test_app_smoke.py -v
```

If you are validating the local package workflow from a clean environment, install the package first:

```bash
pip install -e . --no-deps
pytest tests/test_public_imports.py tests/test_user_workflow.py tests/test_app_smoke.py -v
```
