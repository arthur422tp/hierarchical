def test_public_package_imports():
    import hierarchical_rag

    assert hasattr(hierarchical_rag, "create_ahc_tree")
    assert hasattr(hierarchical_rag, "tree_search")
    assert hasattr(hierarchical_rag, "WordEmbedding")

