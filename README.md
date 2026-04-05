# Hierarchical RAG Retrieval

`hierarchical-rag-retrieval` is a Python library for building a hierarchical retrieval tree over your own text corpus.

The supported public workflow is intentionally small:

- Build embeddings for your own texts.
- Create a retrieval tree with `create_ahc_tree(...)`.
- Query that tree with `tree_search(...)` or `extraction_tree_search(...)`.
- Reuse the same public API from the demo app and from external projects.
- Use retrieval-augmented generation workflows on top of the retrieved passages when you connect an LLM in the demo app or your own application.

## Install

```bash
pip install hierarchical-rag-retrieval
```

For local development from this repository:

```bash
pip install -e .[dev,app]
```

## Quickstart

```python
import numpy as np

from hierarchical_rag import create_ahc_tree, tree_search, WordEmbedding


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
    query="How does land transfer work?",
    model=model,
    chunk_size=100,
    chunk_overlap=20,
)

for item in results:
    print(item)
```

## Supported Public API

```python
from hierarchical_rag import (
    DataDealer,
    RagChunking,
    WordEmbedding,
    create_ahc_tree,
    extraction_tree_search,
    load_tree,
    rerank_texts,
    save_tree,
    tree_search,
)
```

The package no longer exposes the abandoned multi-level retrieval path.

## Demo App

The repository also contains a FastAPI demo that consumes the same public `hierarchical_rag` API.

1. Install the project locally:

```bash
pip install -e .[dev,app]
```

2. Set your OpenAI key if you want to use the `/query` endpoint:

```bash
set OPENAI_API_KEY=your_openai_api_key
```

3. Start the demo:

```bash
python -m uvicorn app.main:app --reload
```

4. Open [http://localhost:8000](http://localhost:8000).

The `/available-texts` route works without an OpenAI key. The `/query` route requires it.

## Data Expectations

The demo app looks for processed corpus files under `data/data_processed/`:

- `{name}.pkl` for the original texts
- `{name}_embeddings.pkl` for the corresponding vectors

## Development Checks

For local repository checks, install the project first:

```bash
pip install -e .[dev,app]
```

Then run the supported checks:

```bash
pytest tests/test_public_imports.py tests/test_user_workflow.py tests/test_app_smoke.py -v
```

## Project Structure

```text
app/                    FastAPI demo app
src/hierarchical_rag/   Public package
src/retrieval/          Backward-compatibility wrappers for supported retrieval internals
src/utils/              Backward-compatibility wrappers for supported utility classes
src/data_processing/    Backward-compatibility wrappers for supported data helpers
tests/                  Public API and demo smoke tests
```

## License

MIT. See `LICENSE`.
