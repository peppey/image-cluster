import hashlib
import json
import zipfile

import pytest

from tools import android_clip_parity as parity
from tools import export_android_clip as exporter


class FakeEvidenceAdapter:
    def __init__(self, evidence):
        self.evidence = evidence

    def read_evidence(self):
        return self.evidence


def _test_bundle(tmp_path, **manifest_overrides):
    checkpoint = tmp_path / "local.safetensors"
    checkpoint.write_bytes(b"synthetic-only")
    checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    artifacts = {name: f"synthetic:{name}".encode() for name in exporter.ARTIFACTS}
    manifest = json.loads(exporter.build_manifest(
        artifacts,
        source_sha256=checkpoint_sha,
        source_url=manifest_overrides.pop("source_url", "https://example.invalid/checkpoint"),
        license_expression=manifest_overrides.pop("license_expression", "LicenseRef-Test"),
        dimensions=512,
        context_length=77,
        input_size=224,
        mean=[0.48145466, 0.4578275, 0.40821073],
        std=[0.26862954, 0.26130258, 0.27577711],
        start_token=49406,
        end_token=49407,
        pad_token=0,
        torch_version=exporter.TORCH_VERSION,
    ))
    manifest.update(manifest_overrides)
    bundle = tmp_path / "model.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        for name, content in artifacts.items():
            archive.writestr(name, content)
    return checkpoint, bundle, checkpoint_sha, hashlib.sha256(bundle.read_bytes()).hexdigest()


def _evidence(identity, runtime_kind, delta=0.0):
    inputs = parity.build_inputs()
    image_ids = [case["id"] for case in inputs["images"]]
    text_ids = [case["id"] for case in inputs["texts"]]

    def vectors(offset=0.0):
        coordinates = [(1, 0), (0.85, 0.5268), (0.5, 0.866), (0, 1),
                       (-0.5, 0.866), (-0.85, 0.5268), (-1, 0)]
        return {
            fixture_id: [x, y + offset] + [0.0] * 510
            for fixture_id, (x, y) in zip(image_ids, coordinates)
        }

    embeddings = {
        "image_embeddings": vectors(delta),
        "text_embeddings": {
            fixture_id: [1.0, delta] + [0.0] * 510
            for fixture_id in text_ids[:3]
        },
    }
    token_result = {"status": "encoded", "tokens": inputs["direct_inputs"]["token_ids"]}
    token_results = {
        fixture_id: (token_result if index < 3 else {"status": "rejected"})
        for index, fixture_id in enumerate(text_ids)
    }
    production_tensors = {
        fixture_id: [0.1 + index * 0.1] * (3 * 224 * 224)
        for index, fixture_id in enumerate(image_ids)
    }
    direct_vector = [1.0, delta] + [0.0] * 510
    return {
        "schema": parity.EVIDENCE_VERSION,
        "runtime_kind": runtime_kind,
        "contract_sha256": identity["contract_sha256"],
        "checkpoint_sha256": identity["checkpoint_sha256"],
        "bundle_sha256": identity["bundle_sha256"],
        "manifest_sha256": identity["manifest_sha256"],
        "android_profile_hash": identity["android_profile_hash"],
        "fixture_sha256": identity["fixture_sha256"],
        "provenance_sha256": identity["provenance_sha256"],
        "license_expression": identity["license_expression"],
        "license_reviewed": True,
        "runtime": (
            "onnxruntime-android-1.20.0" if runtime_kind == "android-device" else
            {"open_clip_torch": "2.24.0", "onnxruntime": "1.20.0", "torch": "2.10.0"}
        ),
        **({"android_api": 35} if runtime_kind == "android-device" else {}),
        "direct_inputs": inputs["direct_inputs"],
        "production_inputs": {
            "image_tensors": production_tensors,
            "token_ids": token_results,
        },
        "direct": {
            "image_embeddings": {"direct_image": direct_vector},
            "text_embeddings": {"direct_text": direct_vector},
        },
        "onnx": {
            "image_embeddings": {"direct_image": direct_vector},
            "text_embeddings": {"direct_text": direct_vector},
        },
        "production": embeddings,
        "production_onnx": embeddings,
    }


def test_contract_and_generated_synthetic_inputs_are_reproducible():
    first = parity.build_inputs()
    second = parity.build_inputs()

    assert parity.CONTRACT_SHA256 == hashlib.sha256(parity.canonical_json(parity.CONTRACT)).hexdigest()
    assert first == second
    assert {case["id"] for case in first["images"]} >= {"exif_rotate_90", "alpha_png", "landscape_odd"}
    assert {case["format"] for case in first["images"]} <= parity.SUPPORTED_FIXTURE_IMAGE_FORMATS
    assert {case["id"] for case in first["texts"]} >= {"html_entities", "unicode_punctuation", "context_boundary"}


def test_fixture_validation_rejects_unapproved_image_extensions():
    inputs = parity.build_inputs()
    inputs["images"][0]["format"] = "../outside"
    inputs["fixture_sha256"] = parity._fixture_content_sha256(inputs)

    with pytest.raises(parity.NotVerified, match="unsupported image format"):
        parity.validate_inputs(inputs)


def test_artifact_validation_requires_local_verified_digests_and_reviewed_license(tmp_path):
    checkpoint, bundle, checkpoint_sha, bundle_sha = _test_bundle(tmp_path)

    identity = parity.validate_model_inputs(
        checkpoint, bundle,
        expected_checkpoint_sha256=checkpoint_sha,
        expected_bundle_sha256=bundle_sha,
        provenance_url="https://example.invalid/checkpoint",
        license_expression="LicenseRef-Test",
        license_reviewed=True,
    )

    assert identity["contract_sha256"] == parity.CONTRACT_SHA256
    assert identity["manifest_sha256"] == hashlib.sha256(
        zipfile.ZipFile(bundle).read("manifest.json")
    ).hexdigest()
    with pytest.raises(parity.NotVerified, match="acknowledgement"):
        parity.validate_model_inputs(
            checkpoint, bundle,
            expected_checkpoint_sha256=checkpoint_sha,
            expected_bundle_sha256=bundle_sha,
            provenance_url="https://example.invalid/checkpoint",
            license_expression="LicenseRef-Test",
            license_reviewed=False,
        )


@pytest.mark.parametrize(
    "url",
    [
        "http://example.invalid/checkpoint",
        "https://user@example.invalid/checkpoint",
        "https://example.invalid/checkpoint?token=private",
        "https://example.invalid/%zz",
        "https://example.invalid/private link",
        "https://example.invalid:bad/checkpoint",
        "https://éxample.invalid/checkpoint",
        "https://localhost/checkpoint",
        "https://192.168.1.10/checkpoint",
    ],
)
def test_private_or_credentialed_provenance_is_rejected(url):
    with pytest.raises(parity.NotVerified, match="provenance"):
        parity._validate_provenance(url, "LicenseRef-Test", True)


@pytest.mark.parametrize("change", ["checkpoint", "bundle", "provenance", "manifest"])
def test_identity_mismatches_fail_closed(tmp_path, change):
    checkpoint, bundle, checkpoint_sha, bundle_sha = _test_bundle(tmp_path)
    if change == "checkpoint":
        checkpoint_sha = "0" * 64
    elif change == "bundle":
        bundle_sha = "0" * 64
    elif change == "provenance":
        provenance = "https://different.invalid/checkpoint"
    elif change == "manifest":
        checkpoint, bundle, checkpoint_sha, bundle_sha = _test_bundle(
            tmp_path, tokenizer_profile="unexpected-tokenizer",
        )
        provenance = "https://example.invalid/checkpoint"
    if change != "provenance" and change != "manifest":
        provenance = "https://example.invalid/checkpoint"

    with pytest.raises(parity.NotVerified):
        parity.validate_model_inputs(
            checkpoint, bundle,
            expected_checkpoint_sha256=checkpoint_sha,
            expected_bundle_sha256=bundle_sha,
            provenance_url=provenance,
            license_expression="LicenseRef-Test",
            license_reviewed=True,
        )


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("exporter", "wrong-exporter"),
        ("opset", 16),
        ("image_loader_profile", "wrong-loader"),
    ],
)
def test_manifest_must_match_android_importer_profile(tmp_path, field, invalid):
    checkpoint, bundle, checkpoint_sha, bundle_sha = _test_bundle(
        tmp_path, **{field: invalid},
    )

    with pytest.raises(parity.NotVerified, match="canonical Android profile"):
        parity.validate_model_inputs(
            checkpoint, bundle,
            expected_checkpoint_sha256=checkpoint_sha,
            expected_bundle_sha256=bundle_sha,
            provenance_url="https://example.invalid/checkpoint",
            license_expression="LicenseRef-Test",
            license_reviewed=True,
        )


def test_fake_adapters_compare_metrics_inputs_and_ranking_without_model_dependencies():
    identity = {
        "contract_sha256": parity.CONTRACT_SHA256,
        "checkpoint_sha256": "1" * 64,
        "bundle_sha256": "2" * 64,
        "manifest_sha256": "3" * 64,
        "android_profile_hash": "4" * 64,
        "provenance_sha256": hashlib.sha256(
            b"https://example.invalid/checkpoint"
        ).hexdigest(),
        "license_expression": "LicenseRef-Test",
        "fixture_sha256": parity.build_inputs()["fixture_sha256"],
    }
    desktop = _evidence(identity, "desktop")
    device = _evidence(identity, "android-device", delta=1e-6)

    report = parity.compare_adapters(
        FakeEvidenceAdapter(desktop),
        FakeEvidenceAdapter(device),
        identity,
    )

    assert report["status"] == "PASS_WITH_SUPPLIED_EVIDENCE"
    assert report["metrics"]["direct_pytorch_vs_android_onnx"]["image_embeddings"]["direct_image"][
        "maximum_absolute_error"
    ] == pytest.approx(1e-6)
    ranking = report["ranking"]["desktop_pytorch_vs_android"]["html_entities"]
    assert ranking["desktop_top_k"] == [
        "landscape_odd", "portrait_odd", "large_landscape", "alpha_png", "grayscale_png",
    ]
    assert ranking["status"] == "PASS"


def test_near_ties_are_explicitly_ambiguous_and_invalid_outputs_fail_closed():
    identity = {
        "contract_sha256": parity.CONTRACT_SHA256,
        "checkpoint_sha256": "1" * 64,
        "bundle_sha256": "2" * 64,
        "manifest_sha256": "3" * 64,
        "android_profile_hash": "4" * 64,
        "fixture_sha256": parity.build_inputs()["fixture_sha256"],
        "provenance_sha256": hashlib.sha256(
            b"https://example.invalid/checkpoint"
        ).hexdigest(),
        "license_expression": "LicenseRef-Test",
    }
    desktop = _evidence(identity, "desktop")
    device = _evidence(identity, "android-device")
    desktop["production"]["image_embeddings"]["portrait_odd"] = [0.99999999, 0.0001] + [0.0] * 510
    device["production"]["image_embeddings"]["portrait_odd"] = [0.99999999, 0.0001] + [0.0] * 510
    report = parity.compare_evidence(desktop, device, identity)
    assert report["ranking"]["desktop_pytorch_vs_android"]["html_entities"]["status"] == "AMBIGUOUS_NEAR_TIE"
    assert report["status"] == "FAIL"

    device["direct_inputs"]["image_channels"] = [float("nan"), 0.4, 0.8]
    with pytest.raises(parity.NotVerified):
        parity.compare_evidence(desktop, device, identity)


def test_direct_input_or_runtime_identity_mismatch_is_not_compared():
    identity = {
        "contract_sha256": parity.CONTRACT_SHA256,
        "checkpoint_sha256": "1" * 64,
        "bundle_sha256": "2" * 64,
        "manifest_sha256": "3" * 64,
        "android_profile_hash": "4" * 64,
        "fixture_sha256": parity.build_inputs()["fixture_sha256"],
        "provenance_sha256": hashlib.sha256(
            b"https://example.invalid/checkpoint"
        ).hexdigest(),
        "license_expression": "LicenseRef-Test",
    }
    desktop = _evidence(identity, "desktop")
    device = _evidence(identity, "android-device")
    device["direct_inputs"]["token_ids"] = [49406, 3, 1125, 49407] + [0] * 73
    with pytest.raises(parity.NotVerified, match="direct tensor/token"):
        parity.compare_evidence(desktop, device, identity)

    device["direct_inputs"] = desktop["direct_inputs"]
    device["bundle_sha256"] = "f" * 64
    with pytest.raises(parity.NotVerified, match="identity mismatch"):
        parity.compare_evidence(desktop, device, identity)

    device["bundle_sha256"] = identity["bundle_sha256"]
    changed = [49406, 3, 1125, 49407] + [0] * 73
    desktop["direct_inputs"]["token_ids"] = changed
    device["direct_inputs"]["token_ids"] = changed
    with pytest.raises(parity.NotVerified, match="canonical fixture"):
        parity.compare_evidence(desktop, device, identity)


def test_matching_omission_of_fixture_ids_is_rejected():
    identity = {
        "contract_sha256": parity.CONTRACT_SHA256,
        "checkpoint_sha256": "1" * 64,
        "bundle_sha256": "2" * 64,
        "manifest_sha256": "3" * 64,
        "android_profile_hash": "4" * 64,
        "provenance_sha256": hashlib.sha256(b"https://example.invalid/checkpoint").hexdigest(),
        "license_expression": "LicenseRef-Test",
        "fixture_sha256": parity.build_inputs()["fixture_sha256"],
    }
    desktop = _evidence(identity, "desktop")
    device = _evidence(identity, "android-device")
    desktop["production"]["image_embeddings"].pop("exif_rotate_270")
    device["production"]["image_embeddings"].pop("exif_rotate_270")

    with pytest.raises(parity.NotVerified, match="omits or adds image fixtures"):
        parity.compare_evidence(desktop, device, identity)


def test_missing_model_evidence_writes_reproducible_not_verified_report(tmp_path):
    output = tmp_path / "report.json"

    status = parity.main(["compare", "--output", str(output)])
    report = json.loads(output.read_text(encoding="utf-8"))

    assert status == 2
    assert report["status"] == "NOT VERIFIED"
    assert report["contract_sha256"] == parity.CONTRACT_SHA256
