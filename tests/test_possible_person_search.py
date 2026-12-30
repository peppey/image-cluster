"""Synthetic local possible-photo search, separate from confirmed results."""
from conftest import make_image
from test_faces import setup
from test_face_integration import face_client
from fastapi.testclient import TestClient
from visual_atlas.api import create_app
from visual_atlas.auth import hash_password


def test_possible_search_multi_person_modes_rejection_and_no_assign(setup):
    repo, store, backend, add_image, _ = setup
    p = store.create_person("A"); other = store.create_person("B")
    def image(name, vectors):
        backend.vectors = vectors; i = add_image(name + ".png"); store.index_image(i)
        return i, store.faces_for_image(i)
    a, af = image("a", [[1,0]]); store.assign(af[0].id,p)
    b, bf = image("b", [[0,1]]); store.assign(bf[0].id,other)
    both, bothf = image("both", [[1,0],[0,1]])
    first, firstf = image("first", [[1,0],[0,1]]); store.assign(firstf[0].id,p)
    assert store.possible_search_ids([p,other],person_mode="and")["ids"] == {both,first}
    assert store.possible_search_ids([p,other],person_mode="or")["ids"] == {both}
    assert store.possible_search_ids([p],person_mode="and")["ids"] == {both}
    store.decide_suggestion(bothf[0].id,p,accept=False)
    assert store.possible_search_ids([p,other],person_mode="and")["ids"] == {first}
    assert store.possible_search_ids([p],person_mode="and")["ids"] == set()
    assert store.faces_for_image(both)[0].person_id is None
    assert {f.image_id for f in store.confirmed_faces(p)} == {a,first}
    cursor = 0; found = set()
    while True:
        page = store.possible_search_ids([other],person_mode="and",after=cursor,limit=1)
        assert page["examined"] <= 1; found |= page["ids"]
        if page["next_after"] is None: break
        cursor = page["next_after"]
    assert found == {both,first}


def test_possible_api_filters_and_local_gate(face_client, ctx, photos):
    for n,name in enumerate(("named.jpg","beach.jpg","home.jpg")):
        make_image(photos/name,color=(30*n,10,20))
    ctx.add_source(str(photos)); face_client.post("/api/sync",json={}); ctx.s.sync.wait(30)
    images = {i["filename"]:i["id"] for i in face_client.get("/api/images").json()["items"]}
    face = face_client.get(f"/api/images/{images['named.jpg']}/faces").json()["faces"][0]
    p = face_client.post("/api/people",json={"name":"Synthetic"}).json()["id"]
    face_client.put(f"/api/faces/{face['id']}/assignment",json={"person_id":p})
    params = {"person_id":p,"mode":"filename","q":"beach"}
    confirmed = face_client.get("/api/search",params=params).json()
    assert confirmed["items"] == []
    url = "/api/faces/possible-search"
    r = face_client.get(url,params=params)
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    assert [i["id"] for i in r.json()["items"]] == [images["beach.jpg"]]
    assert "vector" not in r.text and "person_id" not in r.text and str(photos) not in r.text
    all_possible = face_client.get(url,params={"person_name":"Synthetic"}).json()
    assert {i["id"] for i in all_possible["items"]} == {images["beach.jpg"],images["home.jpg"]}
    assert face_client.get("/api/images",params={"person_id":p}).json()["total"] == 1
    assert face_client.get(url,params={"person_id":p,"limit":51}).status_code == 422
    ctx.config.lan_password_hash = hash_password("correct horse battery")
    remote = TestClient(create_app(ctx,lan_enabled=True,allowed_hosts=["atlas.test"]),base_url="https://atlas.test")
    assert remote.post("/api/login",json={"password":"correct horse battery"},headers={"origin":"https://atlas.test"}).status_code == 200
    assert remote.get(url,params=params).status_code == 403
    face_client.put("/api/faces/settings",json={"enabled":False})
    assert face_client.get(url,params=params).status_code == 409


def test_possible_semantic_query_uses_existing_vectors_and_year(face_client, ctx, photos):
    import numpy as np
    from visual_atlas.embeddings.base import ImageEmbedder, ModelInfo

    class TextFixture(ImageEmbedder):
        @property
        def info(self):
            return ModelInfo("open_clip:fixture:possible", "Fixture", "1", "open_clip", 2, True)
        def embed_images(self, images):
            raise AssertionError("Existing image vectors only")
        def embed_texts(self, texts):
            assert texts == ["sand"]
            return np.array([[1.0,0.0]],dtype=np.float32)

    for n,name in enumerate(("reference.jpg","beach.jpg","home.jpg")):
        make_image(photos/name,color=(30*n,10,20))
    ctx.add_source(str(photos)); face_client.post("/api/sync",json={}); ctx.s.sync.wait(30)
    images = {i["filename"]:i["id"] for i in face_client.get("/api/images").json()["items"]}
    face = face_client.get(f"/api/images/{images['reference.jpg']}/faces").json()["faces"][0]
    p = face_client.post("/api/people",json={"name":"Synthetic"}).json()["id"]
    face_client.put(f"/api/faces/{face['id']}/assignment",json={"person_id":p})
    model_id = "open_clip:fixture:possible"; ctx.config.model = model_id
    ctx.s.repo.upsert_model(model_id,"Fixture","1","open_clip",2)
    ctx.s.repo.store_embeddings(model_id,[images["reference.jpg"],images["beach.jpg"],images["home.jpg"]],
                                 np.array([[1,0],[1,0],[0,1]],dtype=np.float32))
    with ctx.s.db.tx() as c:
        c.execute("UPDATE images SET taken_year=2025 WHERE id=?",(images["beach.jpg"],))
        c.execute("UPDATE images SET taken_year=2026 WHERE id=?",(images["home.jpg"],))
    client = TestClient(create_app(ctx,text_embedder_loader=lambda *_:TextFixture()))
    url = "/api/faces/possible-search"
    params = {"person_id":p,"mode":"semantic","q":"sand"}
    r = client.get(url,params=params)
    assert r.status_code == 200 and r.json()["status"] == "ok"
    assert [i["id"] for i in r.json()["items"]] == [images["beach.jpg"],images["home.jpg"]]
    assert [i["id"] for i in client.get(url,params={**params,"year":2025}).json()["items"]] == [images["beach.jpg"]]
