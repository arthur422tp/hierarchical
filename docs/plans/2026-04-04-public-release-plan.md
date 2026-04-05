# Public Release Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Make the thesis project installable and usable by external users as a Python library for their own corpora, while keeping a working Web demo and removing the abandoned multi-level retrieval path.

**Architecture:** Consolidate supported functionality under one importable package namespace, decouple the library from `app/` configuration and `sys.path` hacks, and make the demo consume the same public API that external users consume. Remove multi-level modules from the supported product surface and back the supported workflow with tests and corrected documentation.

**Tech Stack:** Python, setuptools/pyproject packaging, FastAPI, sentence-transformers, SciPy/fastcluster, pytest

---

### Task 1: Establish package target and failing packaging tests

**Files:**
- Create: `C:\Users\User\Desktop\code_paper\tests\test_public_imports.py`
- Create: `C:\Users\User\Desktop\code_paper\tests\test_user_workflow.py`
- Modify: `C:\Users\User\Desktop\code_paper\pyproject.toml`
- Modify: `C:\Users\User\Desktop\code_paper\setup.py`

**Step 1: Write the failing import test**

```python
def test_public_package_imports():
    import hierarchical_rag
    assert hasattr(hierarchical_rag, "create_ahc_tree")
    assert hasattr(hierarchical_rag, "tree_search")
    assert hasattr(hierarchical_rag, "WordEmbedding")
```

**Step 2: Write the failing user-workflow test**

```python
import numpy as np

class DummyModel:
    def encode(self, values, **kwargs):
        if isinstance(values, str):
            values = [values]
        arr = []
        for text in values:
            arr.append([float(len(text)), float(sum(map(ord, text)) % 97 + 1)])
        result = np.array(arr, dtype=float)
        return result[0] if len(result) == 1 else result

def test_user_can_build_tree_and_search_own_texts():
    from hierarchical_rag import create_ahc_tree, tree_search
    model = DummyModel()
    texts = ["apple contract", "land ownership transfer", "city planning regulation"]
    vectors = model.encode(texts)
    root = create_ahc_tree(vectors, texts)
    results = tree_search(root, "land transfer", model, chunk_size=100, chunk_overlap=20)
    assert results
    assert any("land" in item for item in results)
```

**Step 3: Run tests to verify they fail**

Run: `pytest tests/test_public_imports.py tests/test_user_workflow.py -v`
Expected: FAIL due to missing or broken `hierarchical_rag` public imports.

**Step 4: Update package metadata targets**

- Decide the single supported distribution namespace.
- Align `pyproject.toml` and `setup.py` with the real package layout.
- Remove metadata that points at nonexistent package internals.

**Step 5: Run the tests again**

Run: `pytest tests/test_public_imports.py tests/test_user_workflow.py -v`
Expected: Still failing until code structure is refactored, but package intent is now explicit.

**Step 6: Commit**

```bash
git add pyproject.toml setup.py tests/test_public_imports.py tests/test_user_workflow.py
git commit -m "test: define public package contract"
```

### Task 2: Move supported library code behind one public namespace

**Files:**
- Modify: `C:\Users\User\Desktop\code_paper\src\hierarchical_rag\__init__.py`
- Create or modify: `C:\Users\User\Desktop\code_paper\src\hierarchical_rag\config.py`
- Create or modify: `C:\Users\User\Desktop\code_paper\src\hierarchical_rag\retrieval.py`
- Create or modify: `C:\Users\User\Desktop\code_paper\src\hierarchical_rag\embedding.py`
- Create or modify: `C:\Users\User\Desktop\code_paper\src\hierarchical_rag\chunking.py`
- Create or modify: `C:\Users\User\Desktop\code_paper\src\hierarchical_rag\data_processing.py`
- Modify: `C:\Users\User\Desktop\code_paper\src\retrieval\RAGTree_function.py`
- Modify: `C:\Users\User\Desktop\code_paper\src\retrieval\generated_function.py`
- Modify: `C:\Users\User\Desktop\code_paper\src\utils\word_embedding.py`
- Modify: `C:\Users\User\Desktop\code_paper\src\utils\word_chunking.py`
- Modify: `C:\Users\User\Desktop\code_paper\src\data_processing\data_dealer.py`

**Step 1: Write the minimal package-facing module skeletons**

Create thin package-facing modules that re-export or wrap the supported functions.

**Step 2: Remove `sys.path.append(...)` from library code**

Replace repo-path mutation with package-relative imports or direct local imports.

**Step 3: Move library defaults out of `app.config`**

Define package-owned defaults in `hierarchical_rag.config` or pass them as explicit parameters.

**Step 4: Make `hierarchical_rag.__init__` expose only supported API**

Expose:
- `WordEmbedding`
- `RagChunking`
- `DataDealer`
- `create_ahc_tree`
- `tree_search`
- `extraction_tree_search`
- `save_tree`
- `load_tree`
- `rerank_texts`

**Step 5: Run focused tests**

Run: `pytest tests/test_public_imports.py tests/test_user_workflow.py -v`
Expected: PASS

**Step 6: Commit**

```bash
git add src/hierarchical_rag src/retrieval/RAGTree_function.py src/retrieval/generated_function.py src/utils/word_embedding.py src/utils/word_chunking.py src/data_processing/data_dealer.py
git commit -m "refactor: expose supported library api"
```

### Task 3: Remove abandoned multi-level retrieval modules from product path

**Files:**
- Delete: `C:\Users\User\Desktop\code_paper\src\retrieval\multi_level_index.py`
- Delete: `C:\Users\User\Desktop\code_paper\src\retrieval\multi_level_search.py`
- Modify: `C:\Users\User\Desktop\code_paper\src\retrieval\__init__.py`
- Modify: `C:\Users\User\Desktop\code_paper\src\hierarchical_rag\__init__.py`

**Step 1: Write a failing assertion that public API excludes multi-level functions**

Add to `tests/test_public_imports.py`:

```python
def test_multilevel_api_is_not_public():
    import hierarchical_rag
    assert not hasattr(hierarchical_rag, "multi_level_tree_search")
```

**Step 2: Run the test to verify it fails**

Run: `pytest tests/test_public_imports.py::test_multilevel_api_is_not_public -v`
Expected: FAIL if legacy exports still exist.

**Step 3: Remove exports and delete files**

- Delete multi-level modules
- Remove imports and `__all__` entries
- Remove any remaining references from supported modules

**Step 4: Run tests**

Run: `pytest tests/test_public_imports.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add src/retrieval/__init__.py src/hierarchical_rag/__init__.py
git rm src/retrieval/multi_level_index.py src/retrieval/multi_level_search.py
git commit -m "refactor: remove abandoned multilevel retrieval path"
```

### Task 4: Make the demo app consume the public package

**Files:**
- Modify: `C:\Users\User\Desktop\code_paper\app\main.py`
- Modify: `C:\Users\User\Desktop\code_paper\app\config.py`
- Modify: `C:\Users\User\Desktop\code_paper\app\static\index.html`
- Delete or modify: `C:\Users\User\Desktop\code_paper\app\multi_level_demo.py`
- Create: `C:\Users\User\Desktop\code_paper\tests\test_app_smoke.py`

**Step 1: Write the failing app smoke test**

```python
from fastapi.testclient import TestClient
from app.main import app

def test_available_texts_route_returns_json():
    client = TestClient(app)
    response = client.get("/available-texts")
    assert response.status_code == 200
    assert "available_texts" in response.json()
```

**Step 2: Run the smoke test**

Run: `pytest tests/test_app_smoke.py -v`
Expected: FAIL if the app still depends on repo-only imports or removed modules.

**Step 3: Refactor the app**

- Remove `sys.path.append(...)`
- Import the retrieval API from `hierarchical_rag`
- Remove multi-level demo references
- Keep app-only settings local to `app.config`

**Step 4: Run the smoke test again**

Run: `pytest tests/test_app_smoke.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add app/main.py app/config.py app/static/index.html app/multi_level_demo.py tests/test_app_smoke.py
git commit -m "refactor: align demo app with public package"
```

### Task 5: Rewrite docs around the verified public workflow

**Files:**
- Modify: `C:\Users\User\Desktop\code_paper\README.md`
- Modify: `C:\Users\User\Desktop\code_paper\INSTALL_GUIDE.md`
- Modify: `C:\Users\User\Desktop\code_paper\PUBLISH_STEPS.md`

**Step 1: Rewrite README quickstart**

Document the actual supported workflow:

```python
from hierarchical_rag import create_ahc_tree, tree_search, WordEmbedding
```

Use user-supplied texts in the example, not repo-internal data.

**Step 2: Remove deleted multi-level references**

Delete multi-level sections, examples, and claims from all docs.

**Step 3: Separate library and demo instructions**

- Library install/use path first
- Repo clone + demo path second
- Publishing docs validate true package imports

**Step 4: Run a docs sanity check**

Run: `rg -n "from src|multi_level|sys.path.append" README.md INSTALL_GUIDE.md PUBLISH_STEPS.md`
Expected: no supported-doc references remain.

**Step 5: Commit**

```bash
git add README.md INSTALL_GUIDE.md PUBLISH_STEPS.md
git commit -m "docs: document supported public workflow"
```

### Task 6: Verify the public release path end-to-end

**Files:**
- Modify if needed: `C:\Users\User\Desktop\code_paper\requirements.txt`
- Modify if needed: `C:\Users\User\Desktop\code_paper\MANIFEST.in`

**Step 1: Run the full test suite for supported paths**

Run: `pytest tests/test_public_imports.py tests/test_user_workflow.py tests/test_app_smoke.py -v`
Expected: PASS

**Step 2: Build the package**

Run: `python -m build`
Expected: wheel and sdist created under `dist/`

**Step 3: Validate install metadata**

Run: `python -c "import importlib.metadata as m; print(m.version('hierarchical-rag-retrieval'))"`
Expected: prints package version in the prepared environment

**Step 4: Optional clean-environment install check**

Run in a clean virtualenv or isolated environment:
`pip install dist/<wheel-name>.whl`

Then:

```bash
python -c "from hierarchical_rag import create_ahc_tree, tree_search, WordEmbedding; print('ok')"
```

Expected: PASS

**Step 5: Commit**

```bash
git add requirements.txt MANIFEST.in pyproject.toml setup.py
git commit -m "build: verify public release workflow"
```
