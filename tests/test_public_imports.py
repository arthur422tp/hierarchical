def test_public_package_imports():
    import hierarchical_rag

    assert hasattr(hierarchical_rag, "create_ahc_tree")
    assert hasattr(hierarchical_rag, "tree_search")
    assert hasattr(hierarchical_rag, "WordEmbedding")


def test_multilevel_api_is_not_public():
    import hierarchical_rag

    assert not hasattr(hierarchical_rag, "multi_level_tree_search")
