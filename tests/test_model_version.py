import numpy as np
import pytest

from visual_atlas.db import Database, Repository


def test_model_metadata_cannot_change_while_embeddings_exist(tmp_path):
    db = Database(tmp_path / "atlas.db")
    repo = Repository(db)
    source = repo.add_source("/photos")
    with db.tx() as conn:
        image = repo.insert_image(conn, source, "/photos/a.jpg", "a.jpg", 1, 1, None, None)
    repo.upsert_model("model", "Model", "1", "backend", 2)
    repo.store_embeddings("model", [image], np.array([[1, 0]], dtype=np.float32))

    repo.upsert_model("model", "Renamed", "1", "backend", 2)
    for version, backend, dim in (("2", "backend", 2), ("1", "other", 2), ("1", "backend", 3)):
        with pytest.raises(ValueError, match="Embeddings"):
            repo.upsert_model("model", "Model", version, backend, dim)
    assert repo.list_models()[0]["version"] == "1"
    assert repo.load_matrix("model")[1].shape == (1, 2)

    repo.delete_embeddings_for_model("model")
    repo.upsert_model("model", "Model", "2", "other", 3)
    model = repo.list_models()[0]
    assert (model["version"], model["backend"], model["dim"]) == ("2", "other", 3)
    db.close()
