import numpy as np
from src.retrieval import RAGTree_function as tree

class DummyModel:
    def encode(self, value):
        if isinstance(value, str):
            return np.array([1.0, 0.0])
        return np.tile([1.0, 0.0], (len(value), 1))

def test_bfs_can_select_leaf():
    root = tree.create_ahc_tree(np.array([[1., 0.], [0., 1.]]), ["a", "b"])
    assert tree.tree_search(root, "query", DummyModel(), 100, 40) == ["a"]

def test_optional_embedding_rerank(monkeypatch):
    monkeypatch.setattr(tree, "RERANKER_USE_CROSS_ENCODER", False)
    assert tree.rerank_texts("query", ["a"], DummyModel(), 1) == ["a"]
    assert tree.rerank_texts("query", [], DummyModel(), 1) == []

def test_optional_pipeline_only_for_oversized_candidates(monkeypatch):
    monkeypatch.setattr(tree, "MAX_RESULTS", 1)
    monkeypatch.setattr(tree, "TOP_K", 1)
    monkeypatch.setattr(tree, "RERANKER_ENABLE_IN_PIPELINE", True)
    monkeypatch.setattr(tree, "rerank_texts", lambda q, p, m, k: [p[-1]])
    assert tree._process_retrieved_texts(["a"], [[1., 0.]], "q", DummyModel()) == ["a"]
    assert tree._process_retrieved_texts(["a", "b"], [[1., 0.], [0., 1.]], "q", DummyModel()) == ["b"]
