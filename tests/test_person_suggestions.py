"""Synthetic vectors and fixture images only: explicit local suggestion review."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import shutil

import pytest
from fastapi.testclient import TestClient

from conftest import make_image
from test_faces import setup
from test_face_integration import face_client
from visual_atlas.api import create_app
from visual_atlas.auth import hash_password


def test_reference_pool_rejection_and_manual_override(setup):
    repo, store, backend, add_image, _ = setup
    person = store.create_person("Synthetic A")
    assert store.person_suggestions(person)["references"] == 0

    def new_face(name, vector):
        backend.vectors = [vector]
        image_id = add_image(name + ".png")
        store.index_image(image_id)
        return store.faces_for_image(image_id)[0]

    original = new_face("original", [1.0, 0.0])
    candidate = new_face("candidate", [0.87, 0.493])
    later = new_face("later", [0.5, 0.866])
    rejected = new_face("reject", [1.0, 0.0])
    store.assign(original.id, person)
    pages = []
    after = ""
    while True:
        page = store.person_suggestions(person, after=after, limit=1)
        assert page["examined"] <= 1
        pages += page["items"]
        if not page["next_after"]:
            break
        after = page["next_after"]
    assert {item["face"].id for item in pages} == {candidate.id, rejected.id}
    assert store.suggest(later.id) is None
    assert len(store.confirmed_faces(person)) == 1
    store.decide_suggestion(rejected.id, person, accept=False)
    assert store.suggest(rejected.id) is None
    assert store.faces_for_image(rejected.image_id)[0].state == "unreviewed"
    with pytest.raises(ValueError):
        store.decide_suggestion(rejected.id, person, accept=True)
    store.decide_suggestion(candidate.id, person, accept=True)
    assert store.suggest(later.id).person_id == person
    assert len(store.confirmed_faces(person)) == 2
    assert {item["face"].id for item in store.person_suggestions(person)["items"]} == {later.id}
    # Persistence without calling the detector, and explicit manual correction allowed.
    from visual_atlas.faces import FaceStore
    calls = backend.calls
    store = FaceStore(repo, backend)
    assert store.suggest(rejected.id) is None
    store.assign(rejected.id, person)
    assert len(store.confirmed_faces(person)) == 3
    assert backend.calls == calls


def test_pair_rejection_does_not_promote_ambiguous_alternative(setup):
    repo, store, backend, add_image, _ = setup
    p = store.create_person("A")
    other = store.create_person("B")
    backend.vectors = [[1, 0]]
    a, candidate = [add_image(name) for name in ("a.png", "candidate.png")]
    for i in (a, candidate): store.index_image(i)
    store.assign(store.faces_for_image(a)[0].id, p)
    face = store.faces_for_image(candidate)[0]
    store.decide_suggestion(face.id, p, accept=False)
    backend.vectors = [[0.92, 0.392]]
    b = add_image("b.png"); store.index_image(b)
    store.assign(store.faces_for_image(b)[0].id, other)
    assert store.suggest(face.id) is None
    assert store.person_suggestions(other)["items"] == []
    store.delete_person(p)
    assert repo.db.conn().execute("SELECT count(*) FROM face_suggestion_rejections").fetchone()[0] == 0
    assert store.suggest(face.id).person_id == other


def test_api_local_only_review_and_no_vector_or_path(face_client, ctx, photos):
    for n in range(3): make_image(photos / f"{n}.jpg", color=(n * 30, 30, 70))
    ctx.add_source(str(photos))
    face_client.post("/api/sync", json={}); ctx.s.sync.wait(30)
    images = face_client.get("/api/images").json()["items"]
    faces = [face_client.get(f"/api/images/{item['id']}/faces").json()["faces"][0] for item in images]
    p = face_client.post("/api/people", json={"name": "Synthetic"}).json()["id"]
    url = f"/api/people/{p}/suggestions"
    assert face_client.get(url).json()["references"] == 0
    face_client.put(f"/api/faces/{faces[0]['id']}/assignment", json={"person_id": p})
    response = face_client.get(url)
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    assert len(response.json()["items"]) == 2
    assert response.json()["confirmed"] == 1
    assert "vector" not in response.text and str(photos) not in response.text
    assert face_client.get(url + "?limit=51").status_code == 422
    decide = f"/api/faces/{faces[1]['id']}/suggestion/decision"
    assert face_client.post(decide, json={"person_id": p, "accept": "false"}).status_code == 422
    assert face_client.post(decide, json={"person_id": p, "accept": False}).json() == {"ok": True}
    assert [i["face"]["id"] for i in face_client.get(url).json()["items"]] == [faces[2]["id"]]
    assert face_client.get(f"/api/people/{p}/faces").json()["faces"][0]["id"] == faces[0]["id"]
    assert face_client.post(f"/api/faces/{faces[2]['id']}/suggestion/decision", json={"person_id": p, "accept": True}).json() == {"ok": True}
    assert len(face_client.get(f"/api/people/{p}/faces").json()["faces"]) == 2
    assert face_client.get(url).json()["items"] == []
    assert face_client.get(url).json()["confirmed"] == 2
    ctx.config.lan_enabled = True
    ctx.config.lan_password_hash = hash_password("correct horse battery")
    remote = TestClient(create_app(ctx, lan_enabled=True, allowed_hosts=["atlas.test"]),
                        base_url="https://atlas.test")
    headers = {"origin": "https://atlas.test"}
    assert remote.post("/api/login", json={"password": "correct horse battery"}, headers=headers).status_code == 200
    assert remote.get(url).status_code == 403
    assert remote.post(decide, json={"person_id": p, "accept": True}, headers=headers).status_code == 403
    assert face_client.put("/api/faces/settings", json={"enabled": False}).status_code == 200
    assert face_client.get(url).status_code == 409


@pytest.mark.skipif(not shutil.which("node"), reason="Node not installed")
def test_person_suggestion_display_distinguishes_empty_partial_and_actions():
    js = Path(__file__).parents[1] / "src/visual_atlas/static/app.js"
    script = r"""
const fs = require('fs'); const s = fs.readFileSync(process.argv[1], 'utf8');
const esc = x => String(x), faceCrop = () => '<div>crop</div>';
eval(s.slice(s.indexOf('function personSuggestionPageHtml('),s.indexOf('views.persons = async')) + `
console.log(JSON.stringify([
  personSuggestionPageHtml({references:0,items:[]}),
  personSuggestionPageHtml({references:1,items:[],next_after:'next'}),
  personSuggestionPageHtml({references:1,items:[],next_after:null}),
  personSuggestionPageHtml({references:1,items:[{face:{id:'opaque'},image:{id:3}}]})
]));`);
"""
    result = json.loads(subprocess.check_output(["node", "-e", script, str(js)], text=True))
    assert "Zuerst" in result[0]
    assert "Weitere Bilder" in result[1]
    assert "Keine weiteren" in result[2]
    assert "Unsicherer Vorschlag" in result[3] and "Bestätigen" in result[3] and "Nicht diese Person" in result[3]
