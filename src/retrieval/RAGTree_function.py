"""Compatibility wrapper for the public hierarchical_rag retrieval API."""

from hierarchical_rag.retrieval import (
    Node,
    QueryProcessor,
    build_tree,
    calculate_subtree_depth,
    collect_leaf_texts,
    create_ahc_tree,
    extraction_tree_search,
    find_most_similar_node,
    load_tree,
    query_tree,
    rerank_texts,
    save_tree,
    tree_search,
)

__all__ = [
    "Node",
    "QueryProcessor",
    "build_tree",
    "calculate_subtree_depth",
    "collect_leaf_texts",
    "create_ahc_tree",
    "extraction_tree_search",
    "find_most_similar_node",
    "load_tree",
    "query_tree",
    "rerank_texts",
    "save_tree",
    "tree_search",
]
