from conftest import make_image
from test_face_integration import face_client


def test_confirmed_gallery_count_increases_only_after_manual_suggestion_decision(face_client, ctx, photos):
    for i, name in enumerate(("known.jpg","candidate.jpg","other.jpg")):
        make_image(photos/name, color=(i*40,30,80))
    ctx.add_source(str(photos))
    face_client.post("/api/sync",json={})
    ctx.s.sync.wait(30)
    images={i["filename"]:i["id"] for i in face_client.get("/api/images").json()["items"]}
    def detected(name):
        return face_client.get(f"/api/images/{images[name]}/faces").json()["faces"][0]["id"]
    person=face_client.post("/api/people",json={"name":"Synthetic"}).json()["id"]
    face_client.put(f"/api/faces/{detected('known.jpg')}/assignment",json={"person_id":person})
    params={"person_id":person}
    before=face_client.get("/api/search",params=params).json()
    assert before["total"]==1
    # Broader review is already an explicit opt-in in the existing UI.
    suggested=face_client.get(f"/api/people/{person}/suggestions",params={"broader":True}).json()
    assert {item["image"]["id"] for item in suggested["items"]}=={images["candidate.jpg"],images["other.jpg"]}
    assert face_client.get("/api/search",params=params).json()["total"]==1
    candidate=next(item for item in suggested["items"] if item["image"]["id"]==images["candidate.jpg"])
    decision={"person_id":person,"accept":True,"broader":candidate["tier"]=="broader"}
    assert face_client.post(f"/api/faces/{candidate['face']['id']}/suggestion/decision",json=decision).status_code==200
    updated=face_client.get("/api/search",params=params).json()
    assert updated["total"]==2
    assert {i["id"] for i in updated["items"]}=={images["known.jpg"],images["candidate.jpg"]}
    remaining=face_client.get(f"/api/people/{person}/suggestions",params={"broader":True}).json()
    assert {item["image"]["id"] for item in remaining["items"]}=={images["other.jpg"]}
    other=remaining["items"][0]
    assert face_client.post(f"/api/faces/{other['face']['id']}/suggestion/decision",
                            json={"person_id":person,"accept":False,"broader":other["tier"]=="broader"}).status_code==200
    assert face_client.get("/api/search",params=params).json()["total"]==2
    assert face_client.get(f"/api/people/{person}/suggestions",params={"broader":True}).json()["items"]==[]
