import numpy as np
import pytest

from visual_atlas.embeddings.base import ImageEmbedder, ModelInfo, l2_normalize
from visual_atlas.semantic_labels import CANDIDATES, cached_labels_are_current, label_clusters


class SyntheticTextEmbedder(ImageEmbedder):
    def __init__(self, unsupported=False):
        self.calls = 0
        self.unsupported = unsupported

    @property
    def info(self):
        return ModelInfo("synthetic", "Synthetic", "1", "test", len(CANDIDATES), True)

    def embed_images(self, images):
        raise NotImplementedError

    def embed_texts(self, texts):
        from visual_atlas.embeddings.base import TextSearchNotSupported

        self.calls += len(texts)
        if self.unsupported:
            raise TextSearchNotSupported("Text embeddings unavailable")
        vectors = np.zeros((len(texts), len(CANDIDATES)), dtype=np.float32)
        for row, text in enumerate(texts):
            candidate_index = next(i for i, (_, topic, _) in enumerate(CANDIDATES)
                                   if text.endswith(topic))
            vectors[row, candidate_index] = 1
        return l2_normalize(vectors)


def candidate_vector(name):
    index = next(i for i, (label, _, _) in enumerate(CANDIDATES) if label == name)
    vector = np.zeros(len(CANDIDATES), dtype=np.float32)
    vector[index] = 1
    return vector


def label_for(vectors, embedder=None, cache_dir=None, model_version="fixture-v1"):
    embedder = embedder or SyntheticTextEmbedder()
    ids = np.arange(1, len(vectors) + 1)
    cluster = {"id": "cluster-1", "member_ids": ids.tolist()}
    result = label_clusters([cluster], ids, np.asarray(vectors), "fixture", model_version,
                            embedder, cache_dir)
    return cluster, result


def test_clear_and_mixed_clusters_get_deterministic_descriptive_names():
    celebration = candidate_vector("Familienfeiern")
    clear, success = label_for(np.tile(celebration, (4, 1)))
    assert success and clear["name"] == "Familienfeiern"

    mixed = np.vstack([
        candidate_vector("Wandern"),
        candidate_vector("Wandern"),
        candidate_vector("Natur und Landschaften"),
        candidate_vector("Natur und Landschaften"),
    ])
    first, _ = label_for(mixed)
    second, _ = label_for(mixed[::-1])
    assert first["name"] == second["name"] == "Wanderungen und Natur"


def test_unrelated_mixed_and_uncertain_clusters_use_safe_names():
    mixed = np.vstack([
        candidate_vector("Familienfeiern"),
        candidate_vector("Familienfeiern"),
        candidate_vector("Dokumente"),
        candidate_vector("Dokumente"),
    ])
    cluster, _ = label_for(mixed)
    assert cluster["name"] == "Verschiedene Motive"

    uncertain, _ = label_for(np.zeros((3, len(CANDIDATES)), dtype=np.float32))
    assert uncertain["name"] == "Cluster 1"


def test_missing_text_encoder_uses_generic_name():
    embedder = SyntheticTextEmbedder(unsupported=True)
    cluster, success = label_for(np.tile(candidate_vector("Dokumente"), (3, 1)), embedder)

    assert not success
    assert cluster["name"] == "Cluster 1"
    assert cluster["label_status"] == "unavailable"


def test_text_embeddings_are_cached_by_model_and_vocabulary_version(tmp_path, monkeypatch):
    import visual_atlas.semantic_labels as labels

    vectors = np.tile(candidate_vector("Dokumente"), (3, 1))
    first_embedder = SyntheticTextEmbedder()
    cluster, _ = label_for(vectors, first_embedder, tmp_path)
    assert first_embedder.calls > 0
    assert cached_labels_are_current([cluster], True)

    cached_embedder = SyntheticTextEmbedder()
    label_for(vectors, cached_embedder, tmp_path)
    assert cached_embedder.calls == 0

    changed_model_embedder = SyntheticTextEmbedder()
    label_for(vectors, changed_model_embedder, tmp_path, model_version="fixture-v2")
    assert changed_model_embedder.calls > 0

    monkeypatch.setattr(labels, "VOCABULARY_VERSION", "next")
    assert not cached_labels_are_current([cluster], True)
    changed_vocabulary_embedder = SyntheticTextEmbedder()
    label_for(vectors, changed_vocabulary_embedder, tmp_path, model_version="fixture-v2")
    assert changed_vocabulary_embedder.calls > 0


@pytest.mark.parametrize("name", [
    "Wildtiere", "Vögel", "Spielzeug", "Gärten und Parks", "Sonnenuntergänge",
    "Spielplätze", "Camping", "Schilder", "Märkte", "Feuerwerk",
])
def test_new_everyday_categories_have_clear_synthetic_examples(name):
    vector = candidate_vector(name)
    cluster, _ = label_for(np.tile(vector, (4, 1)))
    assert cluster["name"] == name


def test_near_ties_and_insufficient_member_evidence_do_not_force_a_label():
    food = candidate_vector("Essen")
    documents = candidate_vector("Dokumente")
    near_tie = food + 0.99 * documents
    exact_tie = food + documents
    for vectors in ([near_tie], [near_tie] * 4, [exact_tie] * 4,
                    [food, food, near_tie], [food, food, np.zeros_like(food)]):
        cluster, _ = label_for(vectors)
        assert cluster["name"] == "Cluster 1"

    singleton, _ = label_for([food])
    assert singleton["name"] == "Essen"
    mostly_clear, _ = label_for([food] * 7 + [np.zeros_like(food)] * 3)
    assert mostly_clear["name"] == "Essen"


def test_overlapping_candidate_vectors_still_require_discriminating_evidence():
    class OverlappingTextEmbedder(SyntheticTextEmbedder):
        def embed_texts(self, texts):
            vectors = super().embed_texts(texts)
            return l2_normalize(np.column_stack((vectors, np.ones(len(texts)))))

    camping = np.append(candidate_vector("Camping"), 1)
    signs = np.append(candidate_vector("Schilder"), 1)
    cluster, _ = label_for([camping] * 4, OverlappingTextEmbedder())
    ambiguous, _ = label_for([camping + signs] * 4, OverlappingTextEmbedder())
    assert cluster["name"] == "Camping"
    assert ambiguous["name"] == "Cluster 1"


def test_member_disagreement_requires_supported_mixed_or_combined_names():
    food = candidate_vector("Essen")
    cake = candidate_vector("Kuchen und Backen")
    documents = candidate_vector("Dokumente")
    compatible, _ = label_for([food] * 3 + [cake])
    unrelated, _ = label_for([food] * 3 + [documents])
    assert compatible["name"] == "Essen und Kuchen"
    assert unrelated["name"] == "Verschiedene Motive"
    reversed_cluster, _ = label_for([documents] + [food] * 3)
    assert unrelated["name"] == reversed_cluster["name"]


def test_invalid_or_missing_members_and_wrong_dimensions_are_conservative():
    food = candidate_vector("Essen")
    for invalid in (np.full_like(food, np.nan), np.full_like(food, np.inf),
                    np.full_like(food, 1e-14)):
        cluster, _ = label_for([food, invalid])
        assert cluster["name"] == "Cluster 1"

    cluster, _ = label_for(np.ones((2, len(CANDIDATES) + 1)))
    assert cluster["name"] == "Cluster 1"

    cluster = {"member_ids": [1, 2]}
    label_clusters([cluster], np.array([1]), np.array([food]), "fixture", "1",
                   SyntheticTextEmbedder())
    assert cluster["name"] == "Cluster 1"


def test_invalid_text_vectors_use_unavailable_fallback():
    class InvalidTextEmbedder(SyntheticTextEmbedder):
        def __init__(self, value):
            super().__init__()
            self.value = value

        def embed_texts(self, texts):
            return np.full((len(texts), len(CANDIDATES)), self.value, dtype=np.float32)

    for value in (np.nan, 0):
        cluster, success = label_for([candidate_vector("Essen")], InvalidTextEmbedder(value))
        assert not success
        assert cluster["name"] == "Cluster 1"
        assert cluster["label_status"] == "unavailable"


def test_label_version_invalidates_cached_labels(monkeypatch):
    import visual_atlas.semantic_labels as labels

    cluster, _ = label_for([candidate_vector("Essen")])
    assert cached_labels_are_current([cluster], True)
    monkeypatch.setattr(labels, "LABEL_VERSION", "next")
    assert not cached_labels_are_current([cluster], True)
