"""Synthetic integration coverage for contracts spanning images, faces, and LAN mode."""

import os

import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import make_image
from test_face_integration import face_client
from visual_atlas.api import create_app
from visual_atlas.auth import hash_password
from visual_atlas.faces import Detection


@pytest.fixture
def confirmed_people(face_client, ctx, photos, monkeypatch):
    monkeypatch.setattr(
        ctx.s._face_store.backend,
        "analyze",
        lambda image: [
            Detection((1, 2, 8, 9), 0.99, 0.9, np.array([1.0, 0.0])),
            Detection((10, 12, 18, 16), 0.98, 0.8, np.array([0.0, 1.0])),
        ],
    )
    records = (
        ("both-new.jpg", "2022:01:01 00:00:00", {"A", "B"}),
        ("only-a.jpg", "2021:01:01 00:00:00", {"A"}),
        ("only-b.jpg", "2020:01:01 00:00:00", {"B"}),
        ("both-old.jpg", "2019:01:01 00:00:00", {"A", "B"}),
    )
    for filename, date, _ in records:
        make_image(photos / filename, exif_date=date)
    ctx.add_source(str(photos))
    assert face_client.post("/api/sync", json={}).status_code == 200
    ctx.s.sync.wait(30)
    assert ctx.s.sync.job.state == "completed"

    people = {
        name: face_client.post("/api/people", json={"name": name}).json()["id"]
        for name in ("A", "B")
    }
    images = {
        item["filename"]: item["id"]
        for item in face_client.get("/api/images").json()["items"]
    }
    for filename, _, assigned_people in records:
        faces = face_client.get(f"/api/images/{images[filename]}/faces").json()["faces"]
        assert len(faces) == 2
        assignments = (("A", 0), ("B", 1))
        for person_name, face_index in assignments:
            if person_name in assigned_people:
                response = face_client.put(
                    f"/api/faces/{faces[face_index]['id']}/assignment",
                    json={"person_id": people[person_name]},
                )
                assert response.status_code == 200

    return {
        "client": face_client,
        "ctx": ctx,
        "images": images,
        "people": people,
    }


def test_image_sort_and_pagination_apply_to_confirmed_person_and_or_filters(confirmed_people):
    client = confirmed_people["client"]
    images = confirmed_people["images"]
    people = confirmed_people["people"]

    both_people_page = client.get("/api/images", params=[
        ("person_id", people["A"]),
        ("person_id", people["B"]),
        ("person_mode", "and"),
        ("sort", "date_asc"),
        ("offset", "1"),
        ("limit", "1"),
    ]).json()
    assert both_people_page["total"] == 2
    assert [item["id"] for item in both_people_page["items"]] == [images["both-new.jpg"]]

    either_person_page = client.get("/api/images", params=[
        ("person_id", people["A"]),
        ("person_id", people["B"]),
        ("person_mode", "or"),
        ("sort", "date_asc"),
        ("offset", "1"),
        ("limit", "2"),
    ]).json()
    assert either_person_page["total"] == 4
    assert [item["id"] for item in either_person_page["items"]] == [
        images["only-b.jpg"],
        images["only-a.jpg"],
    ]


def test_lan_sorted_image_pages_hide_local_metadata_and_reject_person_filters(confirmed_people):
    ctx = confirmed_people["ctx"]
    people = confirmed_people["people"]
    ctx.config.lan_password_hash = hash_password("synthetic LAN password")
    remote = TestClient(
        create_app(ctx, lan_enabled=True, allowed_hosts=["atlas.test"]),
        base_url="https://atlas.test",
    )
    headers = {"Origin": "https://atlas.test"}
    login = remote.post(
        "/api/login", json={"password": "synthetic LAN password"}, headers=headers
    )
    assert login.status_code == 200

    page = remote.get("/api/images", params={
        "sort": "date_asc", "offset": 1, "limit": 2,
    }).json()
    assert page["total"] == 4
    assert [item["filename"] for item in page["items"]] == ["only-b.jpg", "only-a.jpg"]
    for item in page["items"]:
        assert {"path", "sha256"}.isdisjoint(item)

    denied = remote.get("/api/images", params=[
        ("person_id", people["A"]),
        ("person_id", people["B"]),
        ("person_mode", "or"),
        ("sort", "date_asc"),
    ])
    assert denied.status_code == 403


@pytest.mark.parametrize(
    ("params", "status_code"),
    [
        ({"person_id": "synthetic-person"}, 200),
        ([("person_id", "synthetic-person")] * 101, 400),
        ({"person_id": "synthetic-person", "limit": 0}, 422),
    ],
    ids=("success", "invalid-person-filter", "query-validation-error"),
)
def test_person_filtered_image_responses_are_never_cacheable(face_client, params, status_code):
    response = face_client.get("/api/images", params=params)

    assert response.status_code == status_code
    assert response.headers.get("cache-control") == "no-store"


def test_lan_date_sort_ignores_unknown_exif_modification_times(ctx, photos):
    known_early = make_image(photos / "known-early.jpg", exif_date="2010:01:01 00:00:00")
    known_late = make_image(photos / "known-late.jpg", exif_date="2020:01:01 00:00:00")
    unknown_a = make_image(photos / "a-unknown.jpg")
    unknown_z = make_image(photos / "z-unknown.jpg")
    unknown_same_first = make_image(photos / "one" / "same.jpg")
    unknown_same_second = make_image(photos / "two" / "same.jpg")

    # Put the modification times in an order that disagrees with filename order.
    os.utime(unknown_a, (2_000_000_000, 2_000_000_000))
    os.utime(unknown_z, (1_000_000_000, 1_000_000_000))
    os.utime(unknown_same_first, (2_100_000_000, 2_100_000_000))
    os.utime(unknown_same_second, (900_000_000, 900_000_000))
    os.utime(known_early, (2_200_000_000, 2_200_000_000))
    os.utime(known_late, (800_000_000, 800_000_000))

    ctx.add_source(str(photos))
    ctx.s.sync.start()
    ctx.s.sync.wait(30)
    assert ctx.s.sync.job.state == "completed"

    ctx.config.lan_password_hash = hash_password("synthetic LAN password")
    remote = TestClient(
        create_app(ctx, lan_enabled=True, allowed_hosts=["atlas.test"]),
        base_url="https://atlas.test",
    )
    headers = {"Origin": "https://atlas.test"}
    login = remote.post(
        "/api/login", json={"password": "synthetic LAN password"}, headers=headers
    )
    assert login.status_code == 200

    with TestClient(create_app(ctx)) as local:
        local_items = local.get("/api/images").json()["items"]
    ids_by_filename = {
        filename: [item["id"] for item in local_items if item["filename"] == filename]
        for filename in ("known-early.jpg", "known-late.jpg", "a-unknown.jpg",
                         "same.jpg", "z-unknown.jpg")
    }
    expected_asc = [
        ids_by_filename["known-early.jpg"][0],
        ids_by_filename["known-late.jpg"][0],
        ids_by_filename["a-unknown.jpg"][0],
        *sorted(ids_by_filename["same.jpg"]),
        ids_by_filename["z-unknown.jpg"][0],
    ]
    expected_desc = [
        ids_by_filename["known-late.jpg"][0],
        ids_by_filename["known-early.jpg"][0],
        *expected_asc[2:],
    ]

    ascending = remote.get("/api/images", params={"sort": "date_asc"})
    descending = remote.get("/api/images", params={"sort": "date_desc"})

    assert ascending.status_code == descending.status_code == 200
    assert [item["id"] for item in ascending.json()["items"]] == expected_asc
    assert [item["id"] for item in descending.json()["items"]] == expected_desc
