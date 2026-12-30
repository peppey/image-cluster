"""Synthetic globally ranked possible-person searches; never actual face data."""
import numpy as np
from conftest import make_image
from test_faces import setup
from test_face_integration import face_client
from fastapi.testclient import TestClient
from visual_atlas.api import create_app
from visual_atlas.auth import hash_password


def test_global_possible_rank_across_windows_and_multiple_references(setup,monkeypatch):
    _, store, backend, add_image, _ = setup
    person=store.create_person("Synthetic")
    def face(name,vector,color=(30,60,90)):
        backend.vectors=[vector]; image=add_image(name+".png",color=color); store.index_image(image)
        return image,store.faces_for_image(image)[0]
    _,a=face("a",[1,0],(1,2,3)); _,b=face("b",[0,1],(2,3,4))
    store.assign(a.id,person); store.assign(b.id,person)
    early=[face(f"weak-{i}",[.86,np.sqrt(1-.86**2)])[0] for i in range(55)]
    low,lf=face("low",[.8,.6]); late,late_face=face("late",[0,1])
    ranked=store.ranked_possible_search_ids([person],person_mode="and")
    assert ranked["status"]=="ok" and ranked["examined"]==57
    assert max(ranked["matches"],key=lambda i:ranked["matches"][i]["face_similarity"])==late
    assert ranked["matches"][late]["face_match_tier"]=="strong"
    assert ranked["matches"][low]["face_match_tier"]=="tentative"
    assert all(ranked["matches"][i]["face_similarity"]<ranked["matches"][late]["face_similarity"] for i in early)
    assert len(store.confirmed_faces(person))==2
    store.decide_suggestion(late_face.id,person,accept=False)
    assert late not in store.ranked_possible_search_ids([person],person_mode="and")["matches"]
    assert store.faces_for_image(late)[0].person_id is None
    monkeypatch.setattr("visual_atlas.faces._MAX_RANKED_SEARCH_FACES",10)
    limited=store.ranked_possible_search_ids([person],person_mode="and")
    assert limited["status"]=="limit" and not limited["ids"] and "Rechenlimit" in limited["message"]


def test_ranked_api_paginates_by_face_similarity_and_preserves_confirmed_only(face_client,ctx,photos):
    names=["ref-one.jpg","ref-two.jpg","weak.jpg","medium.jpg","best.jpg"]
    for i,name in enumerate(names): make_image(photos/name,color=(i*30,20,10))
    ctx.add_source(str(photos)); face_client.post("/api/sync",json={}); ctx.s.sync.wait(30)
    image_ids={i["filename"]:i["id"] for i in face_client.get("/api/images").json()["items"]}
    faces={name:face_client.get(f"/api/images/{image_ids[name]}/faces").json()["faces"][0]["id"] for name in names}
    vectors=([1,0],[0,1],[.8,.6],[.95,np.sqrt(1-.95**2)],[0,1])
    with ctx.s.db.tx() as c:
        for name,v in zip(names,vectors):
            c.execute("UPDATE face_detections SET vector=? WHERE id=?",(np.asarray(v,dtype="<f4").tobytes(),faces[name]))
    person=face_client.post("/api/people",json={"name":"Synthetic"}).json()["id"]
    for name in names[:2]: face_client.put(f"/api/faces/{faces[name]}/assignment",json={"person_id":person})
    confirmed=face_client.get("/api/search",params={"q":"Synthetic","auto_person":True}).json()
    assert {i["id"] for i in confirmed["items"]}=={image_ids[n] for n in names[:2]}
    url="/api/faces/possible-search"; params={"person_name":"Synthetic","ranked":True,"limit":1}
    pages=[]; after=0
    while True:
        response=face_client.get(url,params={**params,"after":after})
        assert response.status_code==200 and response.headers["cache-control"]=="no-store"
        assert str(photos) not in response.text and "vector" not in response.text
        data=response.json(); assert data["status"]=="ok" and data["examined"]==3
        pages+=data["items"]
        if data["next_after"] is None: break
        after=data["next_after"]
    assert [i["filename"] for i in pages]==["best.jpg","medium.jpg","weak.jpg"]
    assert [i["face_match_tier"] for i in pages]==["strong","strong","tentative"]
    assert [i["face_similarity"] for i in pages]==sorted([i["face_similarity"] for i in pages],reverse=True)
    assert face_client.get("/api/images",params={"person_id":person}).json()["total"]==2
    face_client.post(f"/api/faces/{faces['best.jpg']}/suggestion/decision",json={"person_id":person,"accept":False})
    assert face_client.get(url,params=params).json()["items"][0]["filename"]=="medium.jpg"
    ctx.config.lan_password_hash=hash_password("correct horse battery")
    remote=TestClient(create_app(ctx,lan_enabled=True,allowed_hosts=["atlas.test"]),base_url="https://atlas.test")
    assert remote.post("/api/login",json={"password":"correct horse battery"},headers={"origin":"https://atlas.test"}).status_code==200
    assert remote.get(url,params=params).status_code==403
