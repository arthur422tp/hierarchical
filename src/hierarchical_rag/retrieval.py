"""Package-facing retrieval implementation."""

from collections import deque
import pickle

import numpy as np
from langchain.text_splitter import RecursiveCharacterTextSplitter
from scipy.spatial.distance import cdist, cosine
from sklearn.preprocessing import normalize

try:
    from fastcluster import linkage
except ImportError:  # pragma: no cover - dependency fallback
    from scipy.cluster.hierarchy import linkage

from .config import DEFAULT_MAX_RESULTS, DEFAULT_TOP_K


class Node:
    def __init__(self, vector, text=None, index=None, left=None, right=None):
        self.vector = vector
        self.text = text
        self.index = index
        self.left = left
        self.right = right
        self.sample_count = 1
        self.subtree_depth = 0


def calculate_subtree_depth(node):
    if node is None:
        return -1
    left_depth = calculate_subtree_depth(node.left)
    right_depth = calculate_subtree_depth(node.right)
    node.subtree_depth = max(left_depth, right_depth) + 1
    return node.subtree_depth


def build_tree(vectors, texts, linkage_matrix):
    nodes = [
        Node(vector / np.linalg.norm(vector), text, i)
        for i, (vector, text) in enumerate(zip(vectors, texts))
    ]
    current_index = len(vectors)

    for child_one, child_two, _, _ in linkage_matrix:
        child_one = int(child_one)
        child_two = int(child_two)
        count_one = nodes[child_one].sample_count
        count_two = nodes[child_two].sample_count
        new_vector = (
            nodes[child_one].vector * count_one + nodes[child_two].vector * count_two
        ) / (count_one + count_two)
        new_vector /= np.linalg.norm(new_vector)

        new_node = Node(new_vector, None, current_index, nodes[child_one], nodes[child_two])
        new_node.sample_count = count_one + count_two
        nodes.append(new_node)
        current_index += 1

    root = nodes[-1]
    calculate_subtree_depth(root)
    return root


def create_ahc_tree(vectors, texts):
    linkage_matrix = linkage(vectors, method="single", metric="cosine")
    return build_tree(vectors, texts, linkage_matrix)


def rerank_texts(query, passages, model, k):
    query_vector = normalize(np.atleast_2d(model.encode(query)))
    passage_vectors = normalize(np.atleast_2d(model.encode(passages)))
    similarities = np.dot(passage_vectors, query_vector.T).squeeze()
    ranked_indices = np.argsort(similarities)[::-1][:k]
    return [passages[index] for index in ranked_indices]


def save_tree(root, filename):
    with open(filename, "wb") as file:
        pickle.dump(root, file)


def load_tree(filename):
    with open(filename, "rb") as file:
        return pickle.load(file)


class QueryProcessor:
    def __init__(self, text):
        self.text = text

    def text_chunking(self, chunk_size: int, chunk_overlap: int, max_chunks=10):
        splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", " "],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        return splitter.split_text(self.text)[:max_chunks]


def find_most_similar_node(root, query, model):
    min_distance = float("inf")
    most_similar_node = root
    query_vector = model.encode(query)

    queue = deque([root])
    while queue:
        node = queue.popleft()
        if node.left is None and node.right is None:
            continue
        distance = cosine(query_vector, node.vector)
        if distance < min_distance:
            min_distance = distance
            most_similar_node = node
        if node.left:
            queue.append(node.left)
        if node.right:
            queue.append(node.right)

    return most_similar_node


def collect_leaf_texts(node):
    if node.left is None and node.right is None:
        return [node.text], [node.vector]

    texts, vectors = [], []
    if node.left:
        left_texts, left_vectors = collect_leaf_texts(node.left)
        texts.extend(left_texts)
        vectors.extend(left_vectors)
    if node.right:
        right_texts, right_vectors = collect_leaf_texts(node.right)
        texts.extend(right_texts)
        vectors.extend(right_vectors)
    return texts, vectors


def query_tree(root, query, model):
    most_similar_node = find_most_similar_node(root, query, model)
    if most_similar_node.left is None and most_similar_node.right is None:
        return [most_similar_node.text], [most_similar_node.vector]
    return collect_leaf_texts(most_similar_node)


def _process_retrieved_texts(retrieved_texts, retrieved_vectors, sub_query, model):
    if len(retrieved_texts) <= DEFAULT_MAX_RESULTS:
        return retrieved_texts

    query_vector = np.atleast_2d(model.encode(sub_query))
    similarities = 1 - cdist(query_vector, retrieved_vectors, metric="cosine")[0]
    top_indices = np.argsort(similarities)[-DEFAULT_TOP_K:][::-1]
    return [retrieved_texts[index] for index in top_indices]


def _process_queries(queries, root, model):
    results = set()
    for sub_query in queries:
        retrieved_texts, retrieved_vectors = query_tree(root, sub_query, model)
        results.update(
            _process_retrieved_texts(retrieved_texts, retrieved_vectors, sub_query, model)
        )
    return list(results)


def tree_search(root, query: str, model, chunk_size: int, chunk_overlap: int, max_chunks: int = 10):
    queries = [query]
    if len(query) > chunk_size:
        queries = QueryProcessor(query).text_chunking(chunk_size, chunk_overlap, max_chunks)
    return _process_queries(queries, root, model)


def extraction_tree_search(
    root, query: str, model, chunk_size: int, chunk_overlap: int, llm, max_chunks: int = 10
):
    simplified_query = query
    if hasattr(llm, "query_extraction"):
        simplified_query = llm.query_extraction(query)

    queries = [simplified_query]
    if len(simplified_query) > chunk_size:
        queries = QueryProcessor(simplified_query).text_chunking(
            chunk_size, chunk_overlap, max_chunks
        )
    return _process_queries(queries, root, model)
