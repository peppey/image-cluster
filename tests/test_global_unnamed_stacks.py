"""Global anonymous grouping is tentative and only uses synthetic vectors."""
from test_faces import setup


def test_group_across_over_100_photos_and_page_members_without_assignment(setup):
    repo, store, backend, add_image, _ = setup
    ids = set()
    backend.vectors = [[1,0]]
    for i in range(125):
        image_id = add_image(f"photo-{i}.png")
        store.index_image(image_id)
        ids.add(store.faces_for_image(image_id)[0].id)
    backend.vectors = [[0,1]]
    other = add_image("unrelated.png"); store.index_image(other)
    page = store.unnamed_stacks(limit=1)
    assert page["status"] == "ok" and page["examined"] == 126 and page["total_groups"] == 2
    second_page = store.unnamed_stacks(after=page["next_after"],limit=1)
    groups = page["items"] + second_page["items"]
    assert {g["face_count"] for g in groups} == {1,125}
    group = next(g for g in groups if g["face_count"] == 125)
    assert len(group["faces"]) == 3
    all_faces = set(); offset = 0
    while True:
        members = store.unnamed_stack_members(group["group_id"],offset=offset,limit=17)
        assert members["status"] == "ok" and members["total"] == 125
        assert len(members["items"]) <= 17
        for item in members["items"]:
            assert item["face"].person_id is None and item["face"].state == "unreviewed"
            all_faces.add(item["face"].id)
        if members["next_offset"] is None: break
        offset = members["next_offset"]
    assert all_faces == ids
    assert store.unnamed_stacks(limit=1) == page
    # Manual confirmation refreshes the snapshot and removes only that face.
    person = store.create_person("Synthetic")
    member = next(fid for fid in ids if fid != group["group_id"])
    store.assign(member,person)
    updated = store.unnamed_stack_members(group["group_id"],limit=1)
    assert updated["total"] == 124
    assert [face.id for face in store.confirmed_faces(person)] == [member]


def test_complete_link_prevents_weak_transitive_groups_and_limits_are_honest(setup,monkeypatch):
    _, store, backend, add_image, _ = setup
    # Adjacent dots >.85 but endpoints not similar: cannot all share a group.
    for i,vector in enumerate(([1,0],[.9063,.4226],[.6428,.766])):
        backend.vectors = [vector]
        store.index_image(add_image(f"chain-{i}.png"))
    page = store.unnamed_stacks()
    assert page["status"] == "ok"
    assert sorted(g["face_count"] for g in page["items"]) == [1,2]
    monkeypatch.setattr("visual_atlas.faces._MAX_UNNAMED_FACES",2)
    limited = store.unnamed_stacks()
    assert limited["status"] == "limit" and limited["examined"] == 3 and limited["items"] == []
    assert "Grenze" in limited["message"]
    monkeypatch.setattr("visual_atlas.faces._MAX_UNNAMED_FACES",4)
    monkeypatch.setattr("visual_atlas.faces._MAX_UNNAMED_DOT_WORK",1)
    # Cached result was valid under previous limits; force fresh evaluation.
    store._unnamed_groups_cache = None
    limited = store.unnamed_stacks()
    assert limited["status"] == "limit" and limited["items"] == []
    assert "Rechenlimit" in limited["message"]


def test_direct_name_atomic_unique_reuse_and_ambiguity(setup):
    import pytest
    import sqlite3
    from visual_atlas.errors import ConflictError
    repo, store, backend, add_image, _ = setup
    backend.vectors = [[1,0]]
    faces = []
    for i in range(5):
        image_id = add_image(f"name-{i}.png"); store.index_image(image_id)
        faces.append(store.faces_for_image(image_id)[0])
    person = store.name_unnamed_face(faces[0].id,"  Synthetic  ")
    assert store.name_unnamed_face(faces[1].id,"synthetic") == person
    assert len(store.people()) == 1 and len(store.confirmed_faces(person)) == 2
    assert store.faces_for_image(faces[2].image_id)[0].person_id is None
    with pytest.raises(ConflictError,match="bereits zugeordnet"):
        store.name_unnamed_face(faces[0].id,"Do not create")
    with pytest.raises(ConflictError,match="nicht mehr aktuell"):
        store.name_unnamed_face("stale","Do not create")
    assert len(store.people()) == 1
    store.create_person("SYNTHETIC")
    with pytest.raises(ConflictError,match="Mehrere Personen"):
        store.name_unnamed_face(faces[2].id,"Synthetic")
    assert len(store.people()) == 2 and store.faces_for_image(faces[2].image_id)[0].person_id is None
    # Simulate a database write failure after new name insertion: neither survives.
    repo.db.conn().execute("""CREATE TRIGGER test_fail_name BEFORE UPDATE ON face_detections
        WHEN NEW.id='""" + faces[3].id + """' BEGIN SELECT RAISE(ABORT,'fixture'); END""")
    with pytest.raises(sqlite3.IntegrityError):
        store.name_unnamed_face(faces[3].id,"No orphan")
    assert len(store.people()) == 2 and store.faces_for_image(faces[3].image_id)[0].person_id is None
    store.mark_unknown(faces[4].id)
    assert store.name_unnamed_face(faces[4].id,"Other") in {person_id for person_id,_ in store.people()}


def test_expanded_review_groups_only_unambiguous_complete_moderate_matches(setup):
    import numpy as np
    repo, store, backend, add_image, _ = setup
    # Distinct synthetic directions whose every pair matches moderately
    # (.75), beneath the original strong threshold of .85.
    gram = np.full((3, 3), .75)
    np.fill_diagonal(gram, 1)
    vectors = np.linalg.cholesky(gram)
    faces = []
    for i, vector in enumerate(vectors):
        backend.vectors = [vector]
        image_id = add_image(f"moderate-{i}.png", color=(10+i, 60, 90))
        store.index_image(image_id)
        faces.append(store.faces_for_image(image_id)[0])
    standard = store.unnamed_stacks()
    assert [g["face_count"] for g in standard["items"]] == [1, 1, 1]
    expanded = store.unnamed_stacks(broader=True, limit=1)
    assert expanded["total_groups"] == 1
    group = expanded["items"][0]
    assert group["tier"] == "broader" and group["face_count"] == 3
    assert {item["face"].id for item in group["faces"]} == {face.id for face in faces}
    assert all(item["face"].state == "unreviewed" and item["face"].person_id is None
               for item in group["faces"])
    assert store.unnamed_stack_members(group["group_id"], limit=1, broader=True)["total"] == 3
    assert store.unnamed_stack_members(group["group_id"], limit=1)["total"] == 1
    assert store.unnamed_stacks() == standard  # cache is mode-specific
    # A reviewed unknown and stale photo do not participate in extended groups.
    store.mark_unknown(faces[0].id)
    with repo.db.tx() as c:
        c.execute("UPDATE images SET status='missing' WHERE id=?", (faces[1].image_id,))
    updated = store.unnamed_stacks(broader=True)
    assert sorted(g["face_count"] for g in updated["items"]) == [1, 1]
    assert any(g["kind"] == "unknown" for g in updated["items"])
    assert store.people() == []


def test_expanded_review_does_not_chain_or_group_same_photo(setup):
    import math
    _, store, backend, add_image, _ = setup
    # Consecutive pairs have cos(.6) = .825, endpoints only cos(1.2).
    # An ambiguous component is not a provisional stack.
    for i, theta in enumerate((0., .6, 1.2)):
        backend.vectors = [[math.cos(theta), math.sin(theta), 0, 0]]
        store.index_image(add_image(f"moderate-chain-{i}.png", color=(20+i, 60, 90)))
    assert all(g["face_count"] == 1 for g in store.unnamed_stacks(broader=True)["items"])
    # Two indistinguishable faces in one photo compete for another photo;
    # neither receives an extended grouped match.
    backend.vectors = [[0, 0, 1, 0], [0, 0, 1, 0]]
    first = add_image("same-photo.png", color=(30, 60, 90)); store.index_image(first)
    backend.vectors = [[0, 0, .75, math.sqrt(1-.75**2)]]
    other = add_image("other-photo.png", color=(31, 60, 90)); store.index_image(other)
    groups = store.unnamed_stacks(broader=True)["items"]
    assert all(g["face_count"] == 1 for g in groups)
