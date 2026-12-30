"""Synthetic, local-only photo stack overview checks."""
from __future__ import annotations

from conftest import make_image
from test_faces import setup
from test_face_integration import face_client
from visual_atlas.api import create_app
from visual_atlas.auth import hash_password
from fastapi.testclient import TestClient


def test_named_stacks_confirmed_distinct_current_only(setup):
    repo, store, backend, add_image, _ = setup
    p = store.create_person("Named A")
    empty = store.create_person("Named B")
    ids = [add_image(f"photo-{n}.png") for n in range(3)]
    for i in ids: store.index_image(i)
    for face in store.faces_for_image(ids[0]): store.assign(face.id, p)
    store.assign(store.faces_for_image(ids[1])[0].id, p)
    store.assign(store.faces_for_image(ids[2])[0].id, p)
    with repo.db.tx() as c:
        c.execute("UPDATE images SET status='missing' WHERE id=?", (ids[2],))
    page = store.named_stacks(limit=1)
    assert page == {"items": [{"person_id": p, "name": "Named A", "image_count": 2,
                               "image_ids": ids[:2]}], "next_offset": 1}
    assert store.named_stacks(offset=1)["items"][0] == {"person_id": empty, "name": "Named B", "image_count": 0, "image_ids": []}


def test_unnamed_groups_only_tentative_and_protect_unknown(setup):
    repo, store, backend, add_image, _ = setup
    def new_face(name, vectors, quality=.95):
        backend.vectors = vectors; backend.quality = quality
        i = add_image(name + ".png"); store.index_image(i); return store.faces_for_image(i)
    a, same_photo = new_face("a", [[1,0],[1,0]])
    b = new_face("b", [[.95,.312]])[0]
    different = new_face("diff", [[0,1]])[0]
    unknown = new_face("unknown", [[1,0]])[0]; store.mark_unknown(unknown.id)
    poor = new_face("poor", [[1,0]], .5)[0]
    named = new_face("named", [[1,0]])[0]; p = store.create_person("A"); store.assign(named.id,p)
    groups = store.unnamed_stacks()["items"]
    members = [[x["face"] for x in g["faces"]] for g in groups]
    assert {f.id for g in members for f in g} == {a.id,same_photo.id,b.id,different.id,unknown.id,poor.id}
    assert any(len(g) == 2 and b.id in {f.id for f in g} for g in members)
    assert all(len({f.image_id for f in g}) == len(g) for g in members)
    assert all(len(g) == 1 for g in members if {f.id for f in g} & {unknown.id, poor.id, different.id})
    assert any(g["kind"] == "unknown" and g["faces"][0]["face"].id == unknown.id for g in groups)
    assert [f.id for f in store.confirmed_faces(p)] == [named.id]
    assert all(f.person_id is None for group in members for f in group)
    cursor = ""; seen = set()
    while True:
        page = store.unnamed_stacks(after=cursor,limit=2)
        assert page["examined"] == 6
        assert len(page["items"]) <= 2
        for g in page["items"]:
            for item in g["faces"]:
                assert item["face"].id not in seen; seen.add(item["face"].id)
        if not page["next_after"]: break
        cursor = page["next_after"]
    assert seen == {a.id,same_photo.id,b.id,different.id,unknown.id,poor.id}


def test_local_api_stacks_do_not_expose_vectors_or_paths(face_client, ctx, photos):
    for n in range(3): make_image(photos / f"{n}.jpg", color=(30*n,10,20))
    ctx.add_source(str(photos)); face_client.post("/api/sync",json={}); ctx.s.sync.wait(30)
    i = face_client.get("/api/images").json()["items"][0]["id"]
    f = face_client.get(f"/api/images/{i}/faces").json()["faces"][0]["id"]
    p = face_client.post("/api/people",json={"name":"Synthetic"}).json()["id"]
    face_client.put(f"/api/faces/{f}/assignment",json={"person_id":p})
    named = face_client.get("/api/people/stacks")
    unnamed = face_client.get("/api/faces/unnamed-stacks")
    assert named.json()["items"][0]["image_count"] == 1
    assert len(unnamed.json()["items"][0]["faces"]) == 2
    group = unnamed.json()["items"][0]
    assert group["face_count"] == 2 and group["ordinal"] == 1
    members = face_client.get(f"/api/faces/unnamed-stacks/{group['group_id']}/members?limit=1")
    assert members.status_code == 200 and members.headers["cache-control"] == "no-store"
    assert len(members.json()["items"]) == 1 and members.json()["next_offset"] == 1
    for response in (named,unnamed,members):
        assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
        assert "vector" not in response.text and str(photos) not in response.text
    assert face_client.get("/api/faces/unnamed-stacks?limit=101").status_code == 422
    ctx.config.lan_password_hash = hash_password("correct horse battery")
    remote = TestClient(create_app(ctx,lan_enabled=True,allowed_hosts=["atlas.test"]),base_url="https://atlas.test")
    assert remote.post("/api/login",json={"password":"correct horse battery"},headers={"origin":"https://atlas.test"}).status_code == 200
    for route in ("/api/people/stacks","/api/faces/unnamed-stacks",f"/api/faces/unnamed-stacks/{group['group_id']}/members"):
        assert remote.get(route).status_code == 403
    candidate = group["faces"][0]["face"]["id"]
    direct = f"/api/faces/{candidate}/name"
    assert remote.post(direct,json={"name":"Synthetic"},headers={"origin":"https://atlas.test"}).status_code == 403
    assert face_client.post(direct,json={"name":"Synthetic"}).json()["person_id"] == p
    assert face_client.post(direct,json={"name":"No orphan"}).status_code == 409
    assert len(face_client.get("/api/people").json()["people"]) == 1
    assert face_client.get("/api/people/stacks").json()["items"][0]["image_count"] == 2
    face_client.put("/api/faces/settings",json={"enabled":False})
    assert face_client.get("/api/faces/unnamed-stacks").status_code == 409
    assert face_client.post(direct,json={"name":"No orphan"}).status_code == 409
