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

