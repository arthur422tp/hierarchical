"""Minimal retrieval-only workflow; run from repository root."""
import numpy as np
from src.utils.word_embedding import WordEmbedding
from src.retrieval.RAGTree_function import create_ahc_tree, tree_search

def main():
    texts = [
        "土地所有權移轉登記。",
        "都市計畫與土地使用分區管制。",
        "民事契約與代理權。",
    ]
    model = WordEmbedding().load_model()
    root = create_ahc_tree(np.asarray(model.encode(texts)), texts)
    for passage in tree_search(root, "土地所有權如何移轉？", model, 100, 40):
        print(passage)

if __name__ == "__main__":
    main()
