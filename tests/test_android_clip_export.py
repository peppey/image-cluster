import hashlib
import json
import math
import zipfile
from pathlib import Path

import pytest

from tools import export_android_clip as exporter


def _manifest(**overrides):
    values = {
        "source_sha256": "a" * 64,
        "source_url": "https://example.invalid/model.safetensors",
        "license_expression": "LicenseRef-Test",
        "dimensions": 512,
        "context_length": 77,
        "input_size": 224,
        "mean": [0.48145466, 0.4578275, 0.40821073],
        "std": [0.26862954, 0.26130258, 0.27577711],
        "start_token": 49406,
        "end_token": 49407,
        "pad_token": 0,
        "torch_version": exporter.TORCH_VERSION,
    }
    values.update(overrides)
    return exporter.build_manifest(
        {name: f"synthetic-{name}".encode() for name in exporter.ARTIFACTS},
        **values,
    )


def test_exported_bundle_is_deterministic_and_contains_hashed_artifacts(tmp_path):
    artifacts = {name: f"synthetic-{name}".encode() for name in exporter.ARTIFACTS}
    manifest = _manifest()

    first = tmp_path / "first.zip"
    second = tmp_path / "second.zip"
    first_digest = exporter.write_bundle(first, artifacts, manifest)
    second_digest = exporter.write_bundle(second, artifacts, manifest)

    assert first.read_bytes() == second.read_bytes()
    assert first_digest == second_digest == hashlib.sha256(first.read_bytes()).hexdigest()
    with zipfile.ZipFile(first) as bundle:
        assert bundle.namelist() == sorted(["manifest.json", *exporter.ARTIFACTS])
        assert bundle.read("manifest.json") == manifest


@pytest.mark.parametrize(
    "source_url",
    ["http://example.invalid/model", "https://name@example.invalid/model"],
)
def test_manifest_rejects_non_https_or_credentialed_source(source_url):
    with pytest.raises(ValueError, match="HTTPS"):
        _manifest(source_url=source_url)


def test_manifest_rejects_a_different_model_architecture():
    with pytest.raises(ValueError, match="architecture"):
        _manifest(input_size=256)


def test_manifest_records_separate_android_profile_and_declared_provenance():
    manifest = json.loads(_manifest())
    fixture_path = (
        Path(__file__).resolve().parent.parent
        / "app/src/test/resources/android_clip_profile_v1.json"
    )
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))

    assert manifest["profile"] == fixture["android_profile"]
    assert manifest["profile"] != fixture["desktop_profile"]
    assert manifest["model_id"] == "open_clip:ViT-B-32:laion2b_s34b_b79k"
    assert manifest["image_preprocessing"] == exporter.ANDROID_IMAGE_PROFILE
    assert manifest["tokenizer_profile"] == exporter.ANDROID_TOKENIZER_PROFILE
    assert manifest["text_normalization"] == exporter.ANDROID_TEXT_NORMALIZATION
    assert manifest["source_url"] == "https://example.invalid/model.safetensors"
    assert manifest["license_expression"] == "LicenseRef-Test"

    preprocessing = fixture["preprocessing"]
    alpha = (preprocessing["argb"] >> 24) & 0xff
    channels = [
        (preprocessing["argb"] >> shift) & 0xff
        for shift in (16, 8, 0)
    ]
    actual = [
        ((channel * alpha + 255 * (255 - alpha) + 127) // 255 / 255 - mean) / std
        for channel, mean, std in zip(channels, preprocessing["mean"], preprocessing["std"])
    ]
    assert actual == pytest.approx(preprocessing["expected_chw"], abs=1e-6)

    ranking = fixture["embedding_ranking"]
    query = ranking["synthetic_text_embedding"]
    ranked_ids = sorted(
        ranking["synthetic_image_embeddings"],
        key=lambda candidate: -sum(
            q * value
            for q, value in zip(query, candidate["vector"])
        ) / (
            sum(value * value for value in candidate["vector"]) ** 0.5
        ),
    )
    assert [candidate["id"] for candidate in ranked_ids] == ranking["expected_ids"]


def test_synthetic_onnx_plumbing_reference():
    fixture_path = (
        Path(__file__).resolve().parent.parent
        / "app/src/test/resources/android_clip_profile_v1.json"
    )
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))["synthetic_onnx_plumbing"]

    def normalize(vector):
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector]

    def compare(actual, expected):
        errors = [abs(a - b) for a, b in zip(actual, expected, strict=True)]
        cosine = sum(a * b for a, b in zip(actual, expected, strict=True)) / (
            math.sqrt(sum(a * a for a in actual)) * math.sqrt(sum(b * b for b in expected))
        )
        assert max(errors) <= 1e-5
        assert sum(errors) / len(errors) <= 1e-5
        assert cosine >= 0.99999

    # The test-only ONNX graphs average each constant image channel and slice
    # the first three token IDs; neither graph is a CLIP model.
    text = normalize(fixture["tokens"][:3])
    compare(text, fixture["text_embedding"])
    images = []
    for image in fixture["images"]:
        vector = normalize(image["channels"])
        compare(vector, image["embedding"])
        score = sum(a * b for a, b in zip(text, vector, strict=True))
        images.append((image["id"], score))
    ranked = [image_id for image_id, _ in sorted(images, key=lambda item: (-item[1], item[0]))]
    assert ranked == fixture["expected_ids"]
    assert ranked[:1] == fixture["expected_ids"][:1]


@pytest.mark.parametrize(
    "source_url",
    [
        "https://example.invalid/model?token=private",
        "https://example.invalid/model#private",
    ],
)
def test_manifest_rejects_source_urls_with_query_or_fragment(source_url):
    with pytest.raises(ValueError, match="query, or fragment"):
        _manifest(source_url=source_url)


def test_checksum_sidecar_requires_one_digest_bound_to_the_checkpoint_name():
    digest = "a" * 64

    assert exporter.parse_sha256_sidecar(
        f"{digest} *weights.safetensors\n".encode(),
        "weights.safetensors",
    ) == digest
    assert exporter.parse_sha256_sidecar(f"{digest}\n".encode(), "weights.safetensors") == digest

    with pytest.raises(ValueError, match="exactly one"):
        exporter.parse_sha256_sidecar(
            f"{digest} other.safetensors\n".encode(),
            "weights.safetensors",
        )
    with pytest.raises(ValueError, match="exactly one"):
        exporter.parse_sha256_sidecar(
            f"{digest} weights.safetensors\n{'b' * 64} weights.safetensors\n".encode(),
            "weights.safetensors",
        )


def test_checkpoint_snapshot_hashes_the_exact_bounded_file_used_for_export(tmp_path):
    source = tmp_path / "weights.safetensors"
    snapshot = tmp_path / "snapshot.safetensors"
    source.write_bytes(b"synthetic checkpoint")

    digest = exporter.snapshot_checkpoint(source, snapshot)

    assert snapshot.read_bytes() == source.read_bytes()
    assert digest == hashlib.sha256(snapshot.read_bytes()).hexdigest()


def test_bundle_size_limit_does_not_replace_existing_output(tmp_path, monkeypatch):
    output = tmp_path / "model.zip"
    output.write_bytes(b"previous")
    monkeypatch.setattr(exporter, "MAX_ARTIFACT_BYTES", 2)

    with pytest.raises(ValueError, match="size limit"):
        exporter.write_bundle(output, {name: b"too large" for name in exporter.ARTIFACTS}, b"{}")

    assert output.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".fotoatlas-*.zip"))
