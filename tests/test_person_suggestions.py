"""Synthetic vectors and fixture images only: explicit local suggestion review."""
from __future__ import annotations

import json
import math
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


def test_distinct_confirmed_appearances_support_either_tentative_candidate(setup):
    repo, store, backend, add_image, _ = setup
    person = store.create_person("Synthetic person")
    color = 10

    def new_face(name, vector, quality=0.95, same_color=None):
        nonlocal color
        color += 1
        backend.vectors = [vector]
        backend.quality = quality
        image_id = add_image(name + ".png", color=(same_color or color, 60, 90))
        store.index_image(image_id)
        return store.faces_for_image(image_id)[0]

    a = new_face("appearance-a", [1, 0, 0])
    duplicate = new_face("duplicate-a", [1, 0, 0], same_color=11)
    b = new_face("appearance-b", [0, 1, 0])
    target_a = new_face("target-a", [.81, 0, math.sqrt(1 - .81**2)])
    target_b = new_face("target-b", [0, .81, math.sqrt(1 - .81**2)])
    exact = new_face("strong", [1, 0, 0])
    weak_quality = new_face("quality-not-enough", [.81, 0, math.sqrt(1 - .81**2)], .76)
    better_quality_match = new_face("quality-but-stronger-match", [0, .83, math.sqrt(1 - .83**2)], .76)
    below_quality = new_face("below-quality", [1, 0, 0], .74)

    store.assign(a.id, person)
    store.assign(duplicate.id, person)
    assert store.person_suggestions(person)["references"] == 1
    assert store.suggest(target_a.id) is None
    assert store.suggest(target_b.id) is None
    assert store.suggest(exact.id).tier == "strong"

    store.assign(b.id, person)
    assert store.person_suggestions(person)["references"] == 2
    for target in (target_a, target_b, better_quality_match):
        suggestion = store.suggest(target.id)
        assert suggestion is not None
        assert (suggestion.person_id, suggestion.tier, suggestion.reference_count) == (
            person, "tentative", 2)
        assert store.faces_for_image(target.image_id)[0].state == "unreviewed"
    assert store.suggest(weak_quality.id) is None
    assert store.suggest(below_quality.id) is None
    items = store.person_suggestions(person)["items"]
    assert {item["face"].id for item in items} == {target_a.id, target_b.id,
                                                     better_quality_match.id, exact.id}
    assert [item["tier"] for item in items] == ["strong", "tentative", "tentative", "tentative"]
    assert items[1]["face"].id == better_quality_match.id
    assert store.possible_search_ids([person], person_mode="or")["ids"] >= {
        target_a.image_id, target_b.image_id, better_quality_match.image_id}

    store.decide_suggestion(target_a.id, person, accept=False)
    assert store.suggest(target_a.id) is None
    store.mark_unknown(target_b.id)
    assert store.suggest(target_b.id) is None
    assert len(store.confirmed_faces(person)) == 3

    # A stale second appearance must not leave the wider tier enabled.
    with repo.db.tx() as c:
        c.execute("UPDATE images SET sha256=? WHERE id=?", ("changed", b.image_id))
    assert store.person_suggestions(person)["references"] == 1
    assert store.suggest(better_quality_match.id) is None
    assert store.suggest(exact.id).tier == "strong"


def test_tentative_competing_person_and_same_image_do_not_suggest(setup):
    _, store, backend, add_image, _ = setup
    person, other = store.create_person("A"), store.create_person("B")
    def add(name, vectors, color):
        backend.vectors = vectors
        i = add_image(name + ".png", color=(color, 60, 90))
        store.index_image(i)
        return store.faces_for_image(i)
    a = add("a", [[1, 0, 0]], 20)[0]
    b = add("b", [[0, 1, 0]], 30)[0]
    store.assign(a.id, person)
    store.assign(b.id, person)
    target = add("target", [[.81, 0, math.sqrt(1 - .81**2)]], 40)[0]
    assert store.suggest(target.id).tier == "tentative"
    rival = add("rival", [[.2, 0, math.sqrt(1 - .2**2)]], 50)[0]
    store.assign(rival.id, other)
    assert store.suggest(target.id) is None
    assert store.person_suggestions(person)["items"] == []
    same_photo = add("same-image", [[1, 0, 0], [1, 0, 0]], 60)
    store.assign(same_photo[0].id, person)
    assert store.suggest(same_photo[1].id) is None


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
    assert all(item["tier"] == "strong" and item["reference_count"] == 1
               for item in response.json()["items"])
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
  personSuggestionPageHtml({references:1,items:[{face:{id:'opaque'},image:{id:3}}]}),
  personSuggestionPageHtml({references:2,items:[{face:{id:'tentative'},image:{id:4},tier:'tentative',reference_count:2}]})
]));`);
"""
    result = json.loads(subprocess.check_output(["node", "-e", script, str(js)], text=True))
    assert "Zuerst" in result[0]
    assert "Weitere Bilder" in result[1]
    assert "Keine weiteren" in result[2]
    assert "Unsicherer Vorschlag" in result[3] and "Bestätigen" in result[3] and "Nicht diese Person" in result[3]

    assert "Zusätzlicher unsicherer Vorschlag" in result[4]
    assert "einem von 2 bestätigten Beispielfotos" in result[4]
    assert "Bestätigen" in result[4] and "Nicht diese Person" in result[4]
