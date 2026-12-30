"""Synthetic evidence tier and offline cache/API regression checks."""
import numpy as np
from fastapi.testclient import TestClient
from conftest import make_image
from test_semantic_labels import SyntheticTextEmbedder, candidate_vector, label_for
from visual_atlas.api import create_app
from visual_atlas.embeddings.base import ModelInfo
from visual_atlas.semantic_labels import cached_labels_are_current, label_clusters


def test_weak_consistent_broad_signal_adds_tentative_not_automatic():
    food = candidate_vector("Essen")
    docs = candidate_vector("Dokumente")
    examples = [food + .975 * docs] * 4
    cluster, _ = label_for(examples)
    assert cluster["name"] == "Möglich: Essen und Trinken"
    assert cluster["label_status"] == "tentative"
    assert cached_labels_are_current([cluster], True)
    # Confidence gates unchanged: exact and near tie, singleton weak signal,
    # invalid members or strong disagreement still get a neutral/mixed label.
    for vectors in ([food+docs]*4, [food+.99*docs]*4, [examples[0]],
                    [examples[0]]*2+[np.zeros_like(food)], [examples[0]]*4+[docs]):
        uncertain,_ = label_for(vectors)
        assert uncertain["label_status"] in {"uncertain", "mixed"}
    certain,_ = label_for([food]*4)
    assert certain["label_status"] == "automatic" and certain["name"] == "Essen"


def test_tentative_cache_reuses_prompt_vectors_without_loading_model(tmp_path):
    food = candidate_vector("Essen"); docs = candidate_vector("Dokumente")
    vectors = np.asarray([food+.975*docs]*4)
    seed,_ = label_for(vectors, SyntheticTextEmbedder(), tmp_path)
    assert seed["label_status"] == "tentative"
    def forbidden():
        raise AssertionError("No model load on prompt cache hit")
    cluster = {"member_ids":[1,2,3,4]}
    ok = label_clusters([cluster],np.array([1,2,3,4]),vectors,"fixture","fixture-v1",None,tmp_path,
                        embedder_loader=forbidden)
    assert ok and cluster["label_status"] == "tentative"


def test_tentative_api_label_cache_and_theme_remain_readable(ctx, photos, monkeypatch):
    food = candidate_vector("Essen"); docs = candidate_vector("Dokumente")
    model_id = "open_clip:fixture:coverage"; version = "fixture-v1"
    for i in range(4): make_image(photos/f"fixture-{i}.jpg",color=(30*i,20,10))
    sid = ctx.add_source(str(photos)); ctx.s.sync.start([sid]); ctx.s.sync.wait(30)
    ids = [row["id"] for row in ctx.s.repo.query_images(limit=10)[0]]
    ctx.config.model = model_id
    ctx.s.repo.upsert_model(model_id,"Fixture",version,"open_clip",len(food))
    ctx.s.repo.store_embeddings(model_id,ids,np.tile(food+.975*docs,(4,1)))
    class LocalFixture(SyntheticTextEmbedder):
        @property
        def info(self):
            return ModelInfo(model_id,"Fixture",version,"open_clip",len(food),True)
    calls=[]
    def loader(*args):
        calls.append(args); return LocalFixture()
    def forbidden():
        raise AssertionError("Map must not invoke the download-capable sync model factory")
    monkeypatch.setattr(ctx.s.sync,"embedder_factory",forbidden)
    client = TestClient(create_app(ctx,text_embedder_loader=loader))
    first = client.get("/api/clusters").json()
    assert first["label_summary"]["tentative"] == 1 and first["label_summary"]["automatic"] == 0
    assert first["clusters"][0]["name"] == "Möglich: Essen und Trinken"
    assert first["metaclusters"][0]["name"] == "Möglich: Essen und Trinken"
    assert len(calls) == 1
    repeat = client.get("/api/clusters").json()
    assert repeat["computed_at"] == first["computed_at"] and len(calls) == 1
    assert repeat["clusters"][0]["label_status"] == "tentative"


def test_exact_tentative_labels_keep_possible_theme_and_never_join_automatic():
    from visual_atlas.cluster_hierarchy import build_cluster_hierarchy
    from visual_atlas.semantic_labels import LABEL_VERSION,VOCABULARY_VERSION
    version = f"{LABEL_VERSION}:{VOCABULARY_VERSION}"
    clusters = [{"id":name,"name":label,"count":3,"representatives":[],
                "label_status":status,"label_version":cache_version}
                for name,label,status,cache_version in (
                    ("a","Möglich: Draußen und Natur","tentative",version),
                    ("b","  MÖGLICH: DRAUSSEN UND NATUR  ","tentative",version),
                    ("c","Draußen und Natur","automatic",version),
                    ("d","Möglich: Essen und Trinken","tentative",version),
                    ("e","Möglich: Draußen und Natur","tentative","old"),
                    ("f","Möglich: Verschiedene Motive","tentative",version),
                    ("g","Möglich: Verschiedene Motive","tentative",version),
                )]
    centroids = {c["id"]:np.array([1.,0.]) for c in clusters}
    centroids["b"]=np.array([0.,1.])
    result=build_cluster_hierarchy(clusters,centroids)
    group=next(r for r in result if r["cluster_count"]==2)
    assert group["name"]=="Möglich: Draußen und Natur" and group["label_status"]=="tentative"
    assert {c["id"] for c in group["children"]}=={"a","b"}
    assert len(result)==6
    assert all(r["cluster_count"]==1 for r in result if r!=group)
