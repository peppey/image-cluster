import numpy as np
import pytest

from visual_atlas.clustering import (_build_person_candidate_graph, _build_person_postings,
                                     _density_groups_from_neighbors,
                                     _manual_assignment_score, _reference_similarities,
                                     _select_neighbor_indices, embedding_fingerprint,
                                     layout_embeddings)


def test_confirmed_people_can_join_semantically_separate_groups():
    ids = np.arange(1, 9)
    matrix = np.vstack([
        np.tile([1.0, 0.0], (4, 1)),
        np.tile([0.0, 1.0], (4, 1)),
    ])

    semantic = layout_embeddings(ids, matrix)
    weighted = layout_embeddings(
        ids, matrix, person_ids={int(image_id): {"person-a"} for image_id in ids},
        person_weight=1.0,
    )

    assert [cluster["member_ids"] for cluster in semantic["clusters"]] == [
        [1, 2, 3, 4], [5, 6, 7, 8],
    ]
    assert [cluster["member_ids"] for cluster in weighted["clusters"]] == [
        list(range(1, 9)),
    ]
    assert weighted["clusters"][0]["id"] == "cluster-1"
    assert all(weighted["points"][image_id][0] == "cluster-1" for image_id in ids)


def test_disjoint_confirmed_people_attenuate_semantic_neighbors():
    ids = np.arange(1, 13)
    matrix = np.vstack([
        np.tile([1.0, 0.0], (6, 1)),
        np.tile([0.8, 0.6], (6, 1)),
    ])
    people = {int(image_id): {"person-a" if image_id <= 6 else "person-b"}
              for image_id in ids}

    semantic = layout_embeddings(ids, matrix)
    weighted = layout_embeddings(ids, matrix, person_ids=people, person_weight=1.0)

    assert len(semantic["clusters"]) == 1
    assert [cluster["member_ids"] for cluster in weighted["clusters"]] == [
        list(range(1, 7)), list(range(7, 13)),
    ]


def test_more_than_64_disjoint_semantic_faces_cannot_bypass_candidate_limit():
    ids = np.arange(1, 81)
    matrix = np.tile([1.0, 0.0], (len(ids), 1))
    people = {int(image_id): {f"person-{image_id}"} for image_id in ids}

    result = layout_embeddings(ids, matrix, person_ids=people, person_weight=1.0)

    assert result["clusters"] == []
    assert result["outliers"] == ids.tolist()


def test_images_without_confirmed_people_keep_semantic_neighbors():
    ids = np.arange(1, 7)
    matrix = np.tile([1.0, 0.0], (len(ids), 1))
    people = {int(image_id): {f"person-{image_id}"} for image_id in ids[1:]}

    semantic = layout_embeddings(ids, matrix)
    weighted = layout_embeddings(ids, matrix, person_ids=people, person_weight=1.0)

    # The unknown image remains semantically connected to every confirmed image.
    assert semantic["clusters"][0]["member_ids"] == weighted["clusters"][0]["member_ids"]
    assert weighted["clusters"][0]["member_ids"] == ids.tolist()


def test_adaptive_calibration_uses_combined_pair_scores_and_zero_is_semantic():
    normalized = np.array([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]])
    person_ids = [frozenset({"a"}), frozenset({"b"}), frozenset()]
    semantic = _reference_similarities([0, 1, 2], normalized, person_ids, 0.0)
    combined = _reference_similarities([0, 1, 2], normalized, person_ids, 1.0)

    assert semantic[0, 1] == pytest.approx(0.8)
    assert combined[0, 1] == 0.0  # Confirmed but disjoint sets have Jaccard zero.
    assert combined[1, 2] == pytest.approx(0.6)  # Unknown pairs remain semantic.
    assert np.array_equal(
        _reference_similarities([0, 1, 2], normalized, person_ids, 0.0), semantic,
    )


def test_manual_score_only_adjusts_pairs_with_two_confirmed_identities():
    normalized = np.array([[1.0, 0.0], [0.8, 0.6], [0.8, 0.6]])
    prototype = np.array([1.0, 0.0])
    person_ids = [frozenset({"same"}), frozenset(), frozenset({"other"})]

    score = _manual_assignment_score(0, [1, 2], prototype, normalized, person_ids, 0.5)
    # Reference 1 is unknown and contributes no person adjustment; reference 2
    # is confirmed and disjoint, so only its paired semantic similarity is removed.
    assert score == pytest.approx(0.8)


def test_unknown_person_pairs_keep_exact_semantic_clustering():
    ids = np.arange(1, 9)
    matrix = np.vstack([
        np.tile([1.0, 0.0], (4, 1)),
        np.tile([0.0, 1.0], (4, 1)),
    ])
    baseline = layout_embeddings(ids, matrix)

    # A confirmed identity on only one image does not create person similarity.
    result = layout_embeddings(
        ids, matrix, person_ids={1: {"person-a"}}, person_weight=1.0,
    )

    assert result == baseline


def test_frequent_person_candidates_are_symmetric_and_degree_bounded():
    people = [frozenset({"common"}) for _ in range(100)]
    order = np.argsort(np.arange(100), kind="stable")
    postings = _build_person_postings(people, order)

    graph = _build_person_candidate_graph(people, postings)

    assert graph[0] == [1]
    assert graph[-1] == [98]
    assert all(len(candidates) <= 64 for candidates in graph)
    assert all(index in graph[candidate]
               for index, candidates in enumerate(graph) for candidate in candidates)


def test_person_edges_survive_final_top64_and_dbscan_stays_undirected():
    image_count = 73
    person_graph = [[1], [0, 2], [1]] + [[] for _ in range(image_count - 3)]
    neighbors = []
    distractors = list(range(3, image_count))
    for index in range(3):
        similarities = np.zeros(image_count)
        similarities[index] = 1.0
        similarities[distractors] = 0.9
        for candidate in person_graph[index]:
            similarities[candidate] = 0.73
        candidates = sorted(set([index, *distractors, *person_graph[index]]))
        neighbors.append(_select_neighbor_indices(
            similarities, candidates, person_graph[index]))
    neighbors.extend([[index] for index in range(3, image_count)])

    assert all(index in neighbors[candidate]
               for index, candidates in enumerate(neighbors[:3])
               for candidate in candidates if candidate < 3)
    groups = _density_groups_from_neighbors(neighbors, min_samples=3)
    assert groups == [list(range(65))]


def test_more_than_64_semantically_separated_images_of_one_person_stay_connected():
    ids = np.arange(1, 81)
    matrix = np.eye(len(ids), dtype=np.float32)
    people = {int(image_id): {"same-confirmed-person"} for image_id in ids}

    result = layout_embeddings(ids, matrix, person_ids=people, person_weight=1.0)

    assert len(result["clusters"]) == 1
    assert result["clusters"][0]["member_ids"] == ids.tolist()
    assert result["outliers"] == []


def test_unrelated_and_unknown_images_do_not_gain_person_edges():
    ids = np.arange(1, 9)
    matrix = np.eye(len(ids), dtype=np.float32)
    confirmed = {int(image_id): {f"person-{image_id}"} for image_id in ids[:4]}
    confirmed[5] = {"shared"}
    confirmed[6] = {"shared"}
    confirmed[7] = {"shared"}

    result = layout_embeddings(ids, matrix, person_ids=confirmed, person_weight=1.0)

    assert [cluster["member_ids"] for cluster in result["clusters"]] == [[5, 6, 7]]
    assert result["outliers"] == [1, 2, 3, 4, 8]


def test_manual_and_adaptive_outlier_modes_remain_deterministic():
    ids = np.arange(1, 9)
    matrix = np.vstack([
        np.tile([1.0, 0.0], (6, 1)),
        [0.0, 1.0],
        [-1.0, 0.0],
    ])
    person_ids = {int(image_id): {"person-a"} for image_id in ids[:6]}
    person_ids[7] = {"person-a"}

    for mode in ("manual", "adaptive", "dbscan"):
        first = layout_embeddings(
            ids, matrix, assignment_mode=mode, person_ids=person_ids, person_weight=0.7,
        )
        second = layout_embeddings(
            ids, matrix, assignment_mode=mode, person_ids=person_ids, person_weight=0.7,
        )
        assert first == second
        assert 8 in first["outliers"]
        if mode == "dbscan":
            assert first["assigned_count"] == 0


def test_manual_outlier_assignment_uses_confirmed_person_similarity():
    ids = np.arange(1, 9)
    candidate_similarity = 0.5
    matrix = np.vstack([
        np.tile([1.0, 0.0], (6, 1)),
        [candidate_similarity, np.sqrt(1.0 - candidate_similarity ** 2)],
        [-1.0, 0.0],
    ])
    people = {1: {"person-a"}, 7: {"person-a"}}

    semantic_only = layout_embeddings(
        ids, matrix, assignment_mode="manual", assignment_threshold=0.7,
    )
    person_weighted = layout_embeddings(
        ids, matrix, assignment_mode="manual", assignment_threshold=0.7,
        person_ids=people, person_weight=0.5,
    )

    assert 7 in semantic_only["outliers"]
    assert 7 not in person_weighted["outliers"]
    assert person_weighted["points"][7][0] == "cluster-1"
    assert 7 in person_weighted["clusters"][0]["member_ids"]


def test_person_settings_invalidate_only_active_fingerprints():
    ids = np.array([1, 2])
    matrix = np.array([[1.0, 0.0], [0.0, 1.0]])
    people_a = {1: {"person-a"}}
    people_b = {1: {"person-b"}}

    original = embedding_fingerprint("model", "1", ids, matrix)
    assert embedding_fingerprint(
        "model", "1", ids, matrix, person_ids=people_a,
    ) == original
    assert embedding_fingerprint(
        "model", "1", ids, matrix, person_ids=people_a, person_weight=0.5,
    ) != embedding_fingerprint(
        "model", "1", ids, matrix, person_ids=people_b, person_weight=0.5,
    )
    assert embedding_fingerprint(
        "model", "1", ids, matrix, person_ids=people_a, person_weight=0.5,
    ) != embedding_fingerprint(
        "model", "1", ids, matrix, person_ids=people_a, person_weight=0.6,
    )


@pytest.mark.parametrize("weight", [-0.1, 1.1, float("nan"), float("inf")])
def test_person_weight_must_be_finite_and_between_zero_and_one(weight):
    with pytest.raises(ValueError):
        layout_embeddings(np.array([1]), np.array([[1.0, 0.0]]), person_weight=weight)
