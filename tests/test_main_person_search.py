"""Main search recognises only complete opted-in names; results remain distinct."""
from conftest import make_image
from test_face_integration import face_client
from fastapi.testclient import TestClient
from visual_atlas.api import create_app
from visual_atlas.auth import hash_password


def test_exact_name_search_and_separate_tentative_results(face_client, ctx, photos):
    make_image(photos / "confirmed.jpg")
    make_image(photos / "candidate.jpg", color=(10, 90, 90))
    make_image(photos / "Anna-file.jpg", color=(90, 10, 90))
    ctx.add_source(str(photos))
    face_client.post("/api/sync", json={})
    ctx.s.sync.wait(30)
    images = {i["filename"]: i["id"] for i in face_client.get("/api/images").json()["items"]}
    face = face_client.get(f"/api/images/{images['confirmed.jpg']}/faces").json()["faces"][0]
    anna = face_client.post("/api/people", json={"name":"Anna"}).json()["id"]
    face_client.put(f"/api/faces/{face['id']}/assignment", json={"person_id":anna})
    params = {"q":" aNNa ", "auto_person":True}
    result = face_client.get("/api/search", params=params)
    assert result.status_code == 200 and result.headers["cache-control"] == "no-store"
    assert result.json()["person_query"] == "aNNa"
    assert [i["id"] for i in result.json()["items"]] == [images["confirmed.jpg"]]
    tentative = face_client.get("/api/faces/possible-search", params={"person_name":"aNNa"})
    assert {i["id"] for i in tentative.json()["items"]} == {images["candidate.jpg"],images["Anna-file.jpg"]}
    assert "path" not in tentative.json()["items"][0]
    # Explicit filename mode still finds the literal file instead of the person.
    literal = face_client.get("/api/search", params={**params,"mode":"filename"})
    assert "person_query" not in literal.json()
    assert [i["id"] for i in literal.json()["items"]] == [images["Anna-file.jpg"]]
    for query in ("Ann", "Wald Anna", "unknown"):
        response = face_client.get("/api/search", params={"q":query, "auto_person":True})
        assert "person_query" not in response.json()
    # Existing composite syntax does not require the auto flag.
    composite = face_client.get("/api/search", params={"q":"confirmed mit Person Anna","mode":"filename"})
    assert [i["id"] for i in composite.json()["items"]] == [images["confirmed.jpg"]]
    face_client.post("/api/people",json={"name":"Anna"})
    ambiguous = face_client.get("/api/search",params=params).json()
    assert ambiguous["status"] == "ambiguous" and ambiguous["items"] == []
    assert len(ambiguous["people"][0]["candidates"]) == 2
    selected = face_client.get("/api/search",params={"person_id":anna}).json()
    assert [i["id"] for i in selected["items"]] == [images["confirmed.jpg"]]
    assert face_client.get("/api/faces/possible-search",params={"person_name":"Anna"}).status_code == 400
    assert {i["id"] for i in face_client.get("/api/faces/possible-search",params={"person_id":anna}).json()["items"]} == {images["candidate.jpg"],images["Anna-file.jpg"]}
    ctx.config.lan_password_hash = hash_password("correct horse battery")
    remote = TestClient(create_app(ctx,lan_enabled=True,allowed_hosts=["atlas.test"]),base_url="https://atlas.test")
    assert remote.post("/api/login",json={"password":"correct horse battery"},headers={"origin":"https://atlas.test"}).status_code == 200
    assert remote.get("/api/search",params=params).status_code == 403
    ordinary = remote.get("/api/search",params={"q":"Anna","mode":"filename"})
    assert ordinary.status_code == 200 and "person_query" not in ordinary.json()
    face_client.put("/api/faces/settings",json={"enabled":False})
    disabled = face_client.get("/api/search", params=params)
    assert "person_query" not in disabled.json() and "people" not in disabled.json()


def test_disabled_auto_lookup_never_loads_face_store(ctx, monkeypatch):
    def forbidden(*args):
        raise AssertionError("disabled face store must not be accessed")
    monkeypatch.setattr(ctx.s, "face_store", forbidden)
    r = TestClient(create_app(ctx)).get("/api/search",params={"q":"Anna","auto_person":True})
    assert r.status_code == 200 and "person_query" not in r.json()
