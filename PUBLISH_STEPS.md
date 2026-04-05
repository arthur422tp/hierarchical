# Publish Steps

This checklist reflects the supported public release path for `hierarchical-rag-retrieval`.

## 1. Prepare the Environment

```bash
pip install -e .[dev,app]
pip install build twine
```

## 2. Run Supported Tests

```bash
pytest tests/test_public_imports.py tests/test_user_workflow.py tests/test_app_smoke.py -v
```

## 3. Build the Distribution

```bash
python -m build
```

Expected output under `dist/`:

- `hierarchical_rag_retrieval-<version>-py3-none-any.whl`
- `hierarchical_rag_retrieval-<version>.tar.gz`

## 4. Validate the Package Metadata

```bash
python -c "import importlib.metadata as m; print(m.version('hierarchical-rag-retrieval'))"
```

## 5. Validate the Public Import Surface

Install the built wheel in a clean environment and verify the real public API:

```bash
pip install dist/<wheel-name>.whl
python -c "from hierarchical_rag import create_ahc_tree, tree_search, WordEmbedding; print('ok')"
```

## 6. Upload to TestPyPI

```bash
python -m twine upload --repository testpypi dist/*
```

Then install from TestPyPI and re-run the public import check.

## 7. Upload to PyPI

```bash
python -m twine upload dist/*
```

## 8. Tag the Release

```bash
git tag v<version>
git push origin v<version>
```

## Notes

- The supported import path is `hierarchical_rag`, not `src.*`.
- The abandoned multi-level retrieval modules are not part of the published product surface.
- The demo app is repository-local; the library contract is defined by the `hierarchical_rag` package.
