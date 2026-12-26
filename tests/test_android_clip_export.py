import hashlib
import zipfile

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


def test_bundle_size_limit_does_not_replace_existing_output(tmp_path, monkeypatch):
    output = tmp_path / "model.zip"
    output.write_bytes(b"previous")
    monkeypatch.setattr(exporter, "MAX_ARTIFACT_BYTES", 2)

    with pytest.raises(ValueError, match="size limit"):
        exporter.write_bundle(output, {name: b"too large" for name in exporter.ARTIFACTS}, b"{}")

    assert output.read_bytes() == b"previous"
    assert not list(tmp_path.glob(".fotoatlas-*.zip"))
