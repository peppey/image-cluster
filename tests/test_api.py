import pytest
from fastapi.testclient import TestClient

from conftest import make_image
from visual_atlas.api import create_app


@pytest.fixture
def client(ctx):
    return TestClient(create_app(ctx))


def test_api_flow(client, ctx, photos):
    make_image(photos / "a.jpg", exif_date="2018:05:05 12:00:00")
    assert client.get("/api/state").json()["configured"] is True
    sid = client.post("/api/sources", json={"path": str(photos)}).json()["id"]
    assert client.post("/api/sync", json={}).status_code == 200
    ctx.s.sync.wait(30)
    st = client.get("/api/sync/status").json()
    assert st["state"] == "completed" and st["stats"]["new"] == 1
    items = client.get("/api/images?year=2018").json()
    assert items["total"] == 1
    iid = items["items"][0]["id"]
    assert client.get(f"/api/images/{iid}/thumbnail").headers["content-type"] == "image/jpeg"
    assert client.get(f"/api/images/{iid}/preview").status_code == 200
    assert client.get("/api/dashboard").json()["counts"]["available"] == 1
    assert client.get("/api/sources").json()[0]["image_count"] == 1
    assert client.delete(f"/api/sources/{sid}").status_code == 200
    assert (photos / "a.jpg").exists()


def test_errors_are_readable_json(client):
    r = client.post("/api/sources", json={"path": "/gibt/es/nicht"})
    assert r.status_code == 400 and "nicht erreichbar" in r.json()["error"]["message"]
    assert client.get("/api/images/999").status_code == 404


def test_foreign_origin_and_host_rejected(client):
    assert client.post("/api/sync/cancel", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.get("/api/state", headers={"Host": "evil.example"}).status_code == 403
