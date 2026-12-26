import re
import uuid
from pathlib import Path

import pytest

from visual_atlas.db import Database, Repository
from visual_atlas.errors import AtlasError


@pytest.fixture
def repository():
    db = Database(Path(":memory:"))
    yield Repository(db)
    db.close()


@pytest.mark.parametrize(
    "source_id",
    ["A", "z", "7", "_", "-", "letters_09-OK", "x" * 64],
)
def test_add_source_accepts_shared_ids_with_allowed_characters_and_length(repository, source_id):
    added_id = repository.add_source("/shared/path", "shared", source_id)

    source = repository.get_source(added_id)
    assert source["source_id"] == source_id
    assert source["source_type"] == "shared"


@pytest.mark.parametrize(
    "source_id",
    ["has space", "has.dot", "slash/name", "ümlaut", "x" * 65],
)
def test_add_source_rejects_invalid_shared_ids(repository, source_id):
    with pytest.raises(AtlasError, match="gemeinsame Kennung"):
        repository.add_source("/shared/path", "shared", source_id)


def test_add_source_rejects_shared_id_already_used_by_another_shared_source(repository):
    repository.add_source("/shared/path", "shared", "stable-id")
    # Local IDs do not occupy the shared-ID namespace.
    repository.add_source("/local/path", "local", "stable-id")

    with pytest.raises(AtlasError, match="bereits"):
        repository.add_source("/nas/path", "nas", "stable-id")

    assert [source["source_type"] for source in repository.list_sources()] == [
        "local",
        "shared",
    ]


def test_add_source_generates_distinct_stable_ids_for_local_and_shared_sources(repository):
    local_pk = repository.add_source("/local/path")
    shared_pk = repository.add_source("/shared/path", "shared")

    local = repository.get_source(local_pk)
    shared = repository.get_source(shared_pk)
    local_stable_id = local["source_id"]
    shared_stable_id = shared["source_id"]
    uuid.UUID(local_stable_id)
    uuid.UUID(shared_stable_id)

    assert local["source_type"] == "local"
    assert shared["source_type"] == "shared"
    assert local_stable_id != shared_stable_id
    assert re.fullmatch(r"[A-Za-z0-9_-]{1,64}", shared_stable_id)


def test_add_source_applies_shared_id_validation_only_to_shared_sources(repository):
    local_pk = repository.add_source("/local/path", "local", "local id/with spaces")
    shared_pk = repository.add_source("/shared/path", "shared", "shared-id")

    local = repository.get_source(local_pk)
    shared = repository.get_source(shared_pk)
    assert local["source_id"] == "local id/with spaces"
    assert local["source_type"] == "local"
    assert shared["source_id"] == "shared-id"
    assert shared["source_type"] == "shared"
