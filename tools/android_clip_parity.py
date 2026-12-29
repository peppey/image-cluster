#!/usr/bin/env python3
"""Offline-only evidence and comparison tools for Fotoatlas model parity."""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.metadata
import ipaddress
import json
import math
import os
import re
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse

from PIL import Image

try:
    from . import export_android_clip as exporter
except ImportError:
    import export_android_clip as exporter

CONTRACT_VERSION = "fotoatlas.model-parity-contract.v1"
EVIDENCE_VERSION = "fotoatlas.model-parity-evidence.v1"
SUPPORTED_FIXTURE_IMAGE_FORMATS = frozenset({"jpg", "png"})
MAX_REPORT_BYTES = 64 * 1024 * 1024
CONTRACT = {
    "schema": CONTRACT_VERSION,
    "model_id": exporter.MODEL_ID,
    "android_profile": exporter.PROFILE,
    "desktop_profile": exporter.MODEL_ID,
    "image": {
        "desktop_loader": "pillow-exif-transpose-rgb-white-alpha-thumbnail-lanczos-v1",
        "desktop_transform": "open_clip_torch-2.24.0-shortest-edge-bilinear-center-crop-v1",
        "android_loader": "android-bitmapfactory-sampled-exif-transpose-v1",
        "android_transform": exporter.ANDROID_IMAGE_PROFILE,
        "tensor_dtype": "float32",
        "tensor_layout": "NCHW",
        "tensor_shape": [1, 3, 224, 224],
    },
    "text": {
        "desktop_tokenizer": "open_clip_torch-2.24.0-simple-tokenizer-clean-lower",
        "android_tokenizer": exporter.ANDROID_TOKENIZER_PROFILE,
        "desktop_cleanup": "ftfy-html-unescape-whitespace-cleanup",
        "android_cleanup": exporter.ANDROID_TEXT_NORMALIZATION,
        "token_dtype": "int64",
        "context_length": 77,
        "invalid_input_policy": "record-rejection; never silently truncate Android input",
    },
    "embedding": {
        "dimensions": 512,
        "dtype": "float32",
        "normalization": "L2",
    },
    "runtimes": {
        "desktop_pytorch": "torch-2.10.0-cpu-fp32-eval-single-thread",
        "desktop_onnx": "onnxruntime-1.20.0-cpu-sequential",
        "android_device": "onnxruntime-android-1.20.0-single-thread",
    },
    "thresholds": {
        "maximum_absolute_error": 0.02,
        "mean_absolute_error": 0.002,
        "minimum_cosine_similarity": 0.999,
        "top_k": 5,
        "minimum_top_k_agreement": 0.8,
        "near_tie_cosine_margin": 0.0001,
    },
    "threshold_rationale": (
        "For L2-normalized float32 embeddings, 0.02 maximum and 0.002 mean absolute "
        "error are provisional guards for localized and aggregate drift; cosine 0.999 "
        "guards angular agreement. At top-5, 0.8 requires at least four shared results. "
        "A 1e-4 cosine margin avoids claiming stable order for numerically close ranks. "
        "These conservative screening gates are not calibrated against real weights."
    ),
    "shared_cache": "disabled",
}


def canonical_json(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _unsafe_display(value: str) -> bool:
    return any(
        ord(character) < 32 or ord(character) == 127 or
        0x202A <= ord(character) <= 0x202E or
        0x2066 <= ord(character) <= 0x2069
        for character in value
    )


CONTRACT_SHA256 = hashlib.sha256(canonical_json(CONTRACT)).hexdigest()


class NotVerified(ValueError):
    pass


class EvidenceAdapter(Protocol):
    def read_evidence(self) -> dict: ...


class FileEvidenceAdapter:
    def __init__(self, path: Path | None):
        self.path = path

    def read_evidence(self) -> dict:
        if self.path is None:
            raise NotVerified("required local evidence file is missing")
        return _read_evidence(self.path)


def compare_adapters(
    desktop_adapter: EvidenceAdapter,
    android_adapter: EvidenceAdapter,
    identity: dict,
) -> dict:
    return compare_evidence(
        desktop_adapter.read_evidence(),
        android_adapter.read_evidence(),
        identity,
    )


def _snapshot_file(source: Path, destination: Path, limit: int) -> str:
    if source.is_symlink() or not source.is_file():
        raise NotVerified("required local file is missing or is not a regular file")
    digest = hashlib.sha256()
    total = 0
    try:
        with source.open("rb") as input_stream, destination.open("xb") as output_stream:
            while block := input_stream.read(1024 * 1024):
                total += len(block)
                if total > limit:
                    raise NotVerified("local file exceeds the configured size limit")
                digest.update(block)
                output_stream.write(block)
    except OSError as error:
        raise NotVerified("local file could not be read") from error
    return digest.hexdigest()


def _validate_provenance(url: str, license_expression: str, license_reviewed: bool) -> None:
    parsed = urlparse(url)
    if (
        parsed.scheme != "https" or not url.startswith("https://") or not parsed.hostname or
        parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment
    ):
        raise NotVerified("provenance must be a public HTTPS reference without credentials, query, or fragment")
    if len(url) > 2048 or _unsafe_display(url):
        raise NotVerified("provenance contains unsafe display characters or is too long")
    hostname = parsed.hostname.lower().rstrip(".")
    if (re.search(r"%(?![0-9a-fA-F]{2})", url) or
            any(ord(character) <= 0x20 or character in '<>"{}|\\^`' for character in url)):
        raise NotVerified("provenance is not a syntactically valid URI")
    if not hostname.isascii():
        raise NotVerified("provenance hostname must use an ASCII/IDNA representation")
    try:
        port = parsed.port
    except ValueError as error:
        raise NotVerified("provenance is not a syntactically valid URI") from error
    if port is not None and port > 65535:
        raise NotVerified("provenance is not a syntactically valid URI")
    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        address = None
    if address is None and (
        len(hostname) > 253 or any(
            not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
            for label in hostname.split(".")
        )
    ):
        raise NotVerified("provenance hostname is not a valid public URI host")
    if (hostname == "localhost" or hostname.endswith((".localhost", ".local", ".internal")) or
            (address is not None and (address.is_private or address.is_loopback or address.is_link_local or
                                      address.is_reserved or address.is_unspecified))):
        raise NotVerified("provenance must not refer to a private or local host")
    if (not license_reviewed or not license_expression.strip() or len(license_expression) > 128 or
            _unsafe_display(license_expression)):
        raise NotVerified("a reviewed license expression and explicit license acknowledgement are required")


def validate_model_inputs(
    checkpoint: Path,
    bundle: Path,
    *,
    expected_checkpoint_sha256: str,
    expected_bundle_sha256: str,
    provenance_url: str,
    license_expression: str,
    license_reviewed: bool,
) -> dict:
    if (checkpoint is None or bundle is None or expected_checkpoint_sha256 is None or
            expected_bundle_sha256 is None or provenance_url is None or license_expression is None):
        raise NotVerified("local checkpoint, bundle, digests, provenance, and license acknowledgement are required")
    _validate_provenance(provenance_url, license_expression, license_reviewed)
    if not re.fullmatch(r"[0-9a-f]{64}", expected_checkpoint_sha256):
        raise NotVerified("checkpoint SHA-256 must be 64 lowercase hexadecimal characters")
    if not re.fullmatch(r"[0-9a-f]{64}", expected_bundle_sha256):
        raise NotVerified("bundle SHA-256 must be 64 lowercase hexadecimal characters")
    with tempfile.TemporaryDirectory(prefix="fotoatlas-parity-verify-") as temporary:
        checkpoint_snapshot = Path(temporary) / "checkpoint.safetensors"
        bundle_snapshot = Path(temporary) / "model.zip"
        checkpoint_digest = _snapshot_file(
            checkpoint, checkpoint_snapshot, exporter.MAX_CHECKPOINT_BYTES,
        )
        bundle_digest = _snapshot_file(bundle, bundle_snapshot, exporter.MAX_BUNDLE_BYTES)
        if checkpoint_digest != expected_checkpoint_sha256:
            raise NotVerified("local checkpoint does not match the independently supplied SHA-256")
        if bundle_digest != expected_bundle_sha256:
            raise NotVerified("local bundle does not match the independently supplied SHA-256")
        try:
            with zipfile.ZipFile(bundle_snapshot) as archive:
                entries = archive.infolist()
                expected_names = {"manifest.json", *exporter.ARTIFACTS}
                if len(entries) != len(expected_names) or {entry.filename for entry in entries} != expected_names:
                    raise NotVerified("Android bundle contains missing, duplicate, or unexpected entries")
                if any(entry.file_size > exporter.MAX_ARTIFACT_BYTES for entry in entries):
                    raise NotVerified("Android bundle contains an oversized artifact")
                if sum(entry.file_size for entry in entries) > exporter.MAX_BUNDLE_BYTES:
                    raise NotVerified("Android bundle contents exceed the configured size limit")
                if archive.getinfo("manifest.json").file_size > 64 * 1024:
                    raise NotVerified("Android manifest exceeds the configured size limit")
                contents = {name: archive.read(name) for name in expected_names}
            manifest = json.loads(contents["manifest.json"])
        except NotVerified:
            raise
        except (OSError, ValueError, zipfile.BadZipFile, json.JSONDecodeError) as error:
            raise NotVerified("Android bundle or manifest cannot be read") from error
    if not isinstance(manifest, dict):
        raise NotVerified("Android manifest must be a JSON object")

    expected_manifest = {
        "profile": exporter.PROFILE,
        "model_id": exporter.MODEL_ID,
        "checkpoint_sha256": checkpoint_digest,
        "source_url": provenance_url,
        "license_expression": license_expression.strip(),
        "open_clip_version": exporter.OPEN_CLIP_VERSION,
        "exporter": exporter.EXPORTER_VERSION,
        "torch_version": exporter.TORCH_VERSION,
        "onnx_version": exporter.ONNX_VERSION,
        "opset": 17,
        "image_preprocessing": exporter.ANDROID_IMAGE_PROFILE,
        "image_loader_profile": "android-bitmapfactory-sampled-exif-transpose-v1",
        "tokenizer_profile": exporter.ANDROID_TOKENIZER_PROFILE,
        "text_normalization": exporter.ANDROID_TEXT_NORMALIZATION,
        "embedding_dimensions": 512,
        "image_shape": [1, 3, 224, 224],
        "text_shape": [1, 77],
        "context_length": 77,
        "input_size": 224,
        "start_token": 49406,
        "end_token": 49407,
        "pad_token": 0,
        "mean": [0.48145466, 0.4578275, 0.40821073],
        "std": [0.26862954, 0.26130258, 0.27577711],
    }
    if any(manifest.get(key) != value for key, value in expected_manifest.items()):
        raise NotVerified("bundle manifest does not match the verified checkpoint and canonical Android profile")
    for name in ("name", "version"):
        value = manifest.get(name)
        if not isinstance(value, str) or not value.strip() or len(value) > 80 or _unsafe_display(value):
            raise NotVerified(f"bundle manifest has an invalid {name}")
    for name in ("image_input", "image_output", "text_input", "text_output"):
        value = manifest.get(name)
        if not isinstance(value, str) or not value.strip() or len(value) > 128 or _unsafe_display(value):
            raise NotVerified(f"bundle manifest has an invalid {name}")
    digests = manifest.get("sha256")
    if not isinstance(digests, dict) or set(digests) != set(exporter.ARTIFACTS):
        raise NotVerified("bundle manifest has an invalid artifact digest set")
    for name in exporter.ARTIFACTS:
        if hashlib.sha256(contents[name]).hexdigest() != digests[name]:
            raise NotVerified(f"bundle artifact digest mismatch: {name}")

    profile_identity = (
        exporter.PROFILE + "\n" +
        json.dumps(manifest, ensure_ascii=False, separators=(",", ":")) + "\n" +
        "".join(f"{name}:{digests[name]}\n" for name in sorted(digests))
    ).encode("utf-8")
    return {
        "checkpoint_sha256": checkpoint_digest,
        "bundle_sha256": bundle_digest,
        "android_profile": manifest["profile"],
        "manifest_sha256": hashlib.sha256(contents["manifest.json"]).hexdigest(),
        "android_profile_hash": hashlib.sha256(profile_identity).hexdigest(),
        "provenance_sha256": hashlib.sha256(provenance_url.encode("utf-8")).hexdigest(),
        "license_expression": license_expression.strip(),
        "contract_sha256": CONTRACT_SHA256,
    }


def _numeric_metrics(left: list[float], right: list[float]) -> dict:
    if not left or len(left) != len(right):
        raise NotVerified("numeric vectors must have equal non-zero dimensions")
    if any(not math.isfinite(value) for value in (*left, *right)):
        raise NotVerified("embedding vectors must contain only finite numbers")
    errors = [abs(a - b) for a, b in zip(left, right)]
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        raise NotVerified("embedding vectors must have non-zero L2 norm")
    cosine = sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)
    return {
        "maximum_absolute_error": max(errors),
        "mean_absolute_error": sum(errors) / len(errors),
        "cosine_similarity": cosine,
    }


def _vector_metrics(left: list[float], right: list[float]) -> dict:
    if len(left) != CONTRACT["embedding"]["dimensions"]:
        raise NotVerified("embedding vectors do not match the declared dimension")
    return _numeric_metrics(left, right)


def _ranked_ids(query: list[float], candidates: dict[str, list[float]]) -> list[tuple[str, float]]:
    query_norm = math.sqrt(sum(value * value for value in query))
    if not math.isfinite(query_norm) or query_norm == 0:
        raise NotVerified("ranking query must have a finite non-zero norm")
    scores = []
    for identifier, vector in candidates.items():
        if len(vector) != len(query) or any(not math.isfinite(value) for value in vector):
            raise NotVerified("ranking candidates must have finite matching dimensions")
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            raise NotVerified("ranking candidates must have non-zero norm")
        score = sum(a * b for a, b in zip(query, vector)) / (query_norm * norm)
        scores.append((identifier, score))
    return sorted(scores, key=lambda item: (-item[1], item[0]))


def compare_evidence(left: dict, right: dict, identity: dict) -> dict:
    """Compare already captured desktop/device outputs; never infer missing evidence."""
    inputs = build_inputs()
    if identity.get("fixture_sha256") != inputs["fixture_sha256"]:
        raise NotVerified("comparison identity does not reference the canonical fixture set")
    expected_image_ids = {case["id"] for case in inputs["images"]}
    expected_text_ids = {case["id"] for case in inputs["texts"]}
    expected_direct = inputs["direct_inputs"]
    for evidence in (left, right):
        if evidence.get("schema") != EVIDENCE_VERSION:
            raise NotVerified("evidence schema is missing or unsupported")
        for name in ("contract_sha256", "checkpoint_sha256", "bundle_sha256", "manifest_sha256"):
            if evidence.get(name) != identity.get(name):
                raise NotVerified(f"evidence identity mismatch: {name}")
    if left.get("runtime_kind") != "desktop" or right.get("runtime_kind") != "android-device":
        raise NotVerified("desktop and actual Android-device evidence must be labeled separately")
    for name in (
        "fixture_sha256", "android_profile_hash", "provenance_sha256", "license_expression",
    ):
        if left.get(name) != right.get(name) or left.get(name) != identity.get(name):
            raise NotVerified(f"evidence identity mismatch: {name}")
    if right.get("license_reviewed") is not True:
        raise NotVerified("Android evidence lacks the explicit reviewed-license acknowledgement")
    if right.get("runtime") != "onnxruntime-android-1.20.0" or \
            not isinstance(right.get("android_api"), int) or right["android_api"] < 26:
        raise NotVerified("Android runtime identity or API level is missing or unsupported")
    if left.get("runtime") != {
        "open_clip_torch": "2.24.0",
        "onnxruntime": "1.20.0",
        "torch": "2.10.0",
    }:
        raise NotVerified("desktop runtime identity does not match the canonical contract")
    if left.get("direct_inputs") != right.get("direct_inputs"):
        raise NotVerified("direct tensor/token inputs differ; numerical comparison is not valid")
    direct_inputs = left["direct_inputs"]
    if direct_inputs != expected_direct:
        raise NotVerified("direct tensor/token inputs do not match the canonical fixture")

    for evidence, stages in (
        (left, ("direct", "onnx", "production", "production_onnx")),
        (right, ("direct", "production")),
    ):
        for stage_name in stages:
            stage = evidence.get(stage_name)
            if not isinstance(stage, dict):
                raise NotVerified(f"missing output set: {stage_name}")
            image_vectors = stage.get("image_embeddings")
            text_vectors = stage.get("text_embeddings")
            expected_images = {"direct_image"} if stage_name in ("direct", "onnx") else expected_image_ids
            if not isinstance(image_vectors, dict) or set(image_vectors) != expected_images:
                raise NotVerified(f"{stage_name} omits or adds image fixtures")
            if not isinstance(text_vectors, dict):
                raise NotVerified(f"{stage_name} text embedding results are missing")
            if stage_name in ("direct", "onnx") and set(text_vectors) != {"direct_text"}:
                raise NotVerified(f"{stage_name} direct text embedding is missing or has unexpected IDs")
        production_tokens = evidence.get("production_inputs", {}).get("token_ids")
        production_tensors = evidence.get("production_inputs", {}).get("image_tensors")
        if not isinstance(production_tokens, dict) or set(production_tokens) != expected_text_ids:
            raise NotVerified("production tokenizer results omit or add fixture IDs")
        if not isinstance(production_tensors, dict) or set(production_tensors) != expected_image_ids:
            raise NotVerified("production image tensors omit or add fixture IDs")
        for stage_name in ("production", "production_onnx") if evidence is left else ("production",):
            stage = evidence[stage_name]
            token_ids = {
                fixture_id for fixture_id, result in production_tokens.items()
                if isinstance(result, dict) and result.get("status") == "encoded"
            }
            if set(stage["text_embeddings"]) != token_ids:
                raise NotVerified(f"{stage_name} text embedding IDs do not match encoded text fixtures")
        direct_stage = evidence["direct"]
        if set(direct_stage["text_embeddings"]) != {"direct_text"}:
            raise NotVerified("direct text embedding is missing or has unexpected IDs")
    for kind in ("image_tensors",):
        if set(left["production_inputs"][kind]) != expected_image_ids or \
                set(right["production_inputs"][kind]) != expected_image_ids:
            raise NotVerified("production image tensor fixtures differ from the canonical set")

    metrics = {}
    thresholds = CONTRACT["thresholds"]
    passed = True
    comparisons = {
        "direct_pytorch_vs_android_onnx": (left.get("direct"), right.get("direct")),
        "direct_desktop_onnx_vs_android_onnx": (left.get("onnx"), right.get("direct")),
        "production_desktop_pytorch_vs_android_onnx": (left.get("production"), right.get("production")),
        "production_desktop_onnx_vs_android_onnx": (
            left.get("production_onnx"), right.get("production"),
        ),
    }
    for label, (left_stage, right_stage) in comparisons.items():
        if not isinstance(left_stage, dict) or not isinstance(right_stage, dict):
            raise NotVerified(f"missing output set: {label}")
        metrics[label] = {}
        for kind in ("image_embeddings", "text_embeddings"):
            left_vectors, right_vectors = left_stage.get(kind), right_stage.get(kind)
            if not isinstance(left_vectors, dict) or not isinstance(right_vectors, dict):
                raise NotVerified(f"missing {label} {kind}")
            if set(left_vectors) != set(right_vectors):
                raise NotVerified(f"{label} has missing or extra {kind} fixture IDs")
            common_ids = set(left_vectors)
            metrics[label][kind] = {
                fixture_id: _vector_metrics(left_vectors[fixture_id], right_vectors[fixture_id])
                for fixture_id in sorted(common_ids)
            }
            for values in metrics[label][kind].values():
                passed = passed and (
                    values["maximum_absolute_error"] <= thresholds["maximum_absolute_error"] and
                    values["mean_absolute_error"] <= thresholds["mean_absolute_error"] and
                    values["cosine_similarity"] >= thresholds["minimum_cosine_similarity"]
                )

    desktop_tokens = left.get("production_inputs", {}).get("token_ids")
    device_tokens = right.get("production_inputs", {}).get("token_ids")
    if not isinstance(desktop_tokens, dict) or not isinstance(device_tokens, dict):
        raise NotVerified("production tokenizer results are missing")
    tokenizer_comparison = {}
    for fixture_id in sorted(set(desktop_tokens) | set(device_tokens)):
        left_result = desktop_tokens.get(fixture_id, {"status": "missing"})
        right_result = device_tokens.get(fixture_id, {"status": "missing"})
        if not isinstance(left_result, dict) or not isinstance(right_result, dict):
            raise NotVerified("tokenizer result entries must be objects")
        if left_result.get("status") not in ("encoded", "rejected") or \
                right_result.get("status") not in ("encoded", "rejected"):
            raise NotVerified("tokenizer result has an invalid status")
        same = left_result == right_result
        if (left_result.get("status") == "encoded" and
                (not isinstance(left_result.get("tokens"), list) or
                 len(left_result["tokens"]) != 77 or
                 any(not isinstance(token, int) or token < 0 or token > 49407
                     for token in left_result["tokens"]))):
            raise NotVerified("desktop token result does not match the int64 context contract")
        if (right_result.get("status") == "encoded" and
                (not isinstance(right_result.get("tokens"), list) or
                 len(right_result["tokens"]) != 77 or
                 any(not isinstance(token, int) or token < 0 or token > 49407
                     for token in right_result["tokens"]))):
            raise NotVerified("Android token result does not match the int64 context contract")
        tokenizer_comparison[fixture_id] = {
            "desktop_status": left_result.get("status"),
            "android_status": right_result.get("status"),
            "same": same,
        }
        if (left_result.get("status") == right_result.get("status") == "encoded" and
                isinstance(left_result.get("tokens"), list) and isinstance(right_result.get("tokens"), list)):
            left_ids, right_ids = left_result["tokens"], right_result["tokens"]
            mismatches = [
                {"index": index, "desktop": a, "android": b}
                for index, (a, b) in enumerate(zip(left_ids, right_ids))
                if a != b
            ]
            tokenizer_comparison[fixture_id].update({
                "desktop_length": len(left_ids),
                "android_length": len(right_ids),
                "mismatch_count": len(mismatches) + abs(len(left_ids) - len(right_ids)),
                "mismatches": mismatches[:32],
                "length_mismatch": len(left_ids) != len(right_ids),
            })
            same = same and not mismatches and len(left_ids) == len(right_ids)
            tokenizer_comparison[fixture_id]["same"] = same
        passed = passed and same
    for required_rejection in ("context_boundary", "blank_invalid"):
        if device_tokens.get(required_rejection, {}).get("status") != "rejected":
            raise NotVerified(f"Android did not reject invalid/boundary input: {required_rejection}")

    input_metrics = {}
    for key in ("image_tensors",):
        left_values = left.get("production_inputs", {}).get(key)
        right_values = right.get("production_inputs", {}).get(key)
        if not isinstance(left_values, dict) or not isinstance(right_values, dict):
            raise NotVerified(f"missing production input {key}")
        if set(left_values) != set(right_values):
            raise NotVerified(f"production input fixture IDs differ: {key}")
        if not left_values or any(
            not isinstance(values, list) or len(values) != 3 * 224 * 224
            for side in (left_values, right_values)
            for values in side.values()
        ):
            raise NotVerified("production image tensors must be full 1x3x224x224 float32 vectors")
        input_metrics[key] = {
            fixture_id: _numeric_metrics(left_values[fixture_id], right_values[fixture_id])
            for fixture_id in sorted(left_values)
        }
        passed = passed and all(
            value["maximum_absolute_error"] <= thresholds["maximum_absolute_error"] and
            value["mean_absolute_error"] <= thresholds["mean_absolute_error"] and
            value["cosine_similarity"] >= thresholds["minimum_cosine_similarity"]
            for value in input_metrics[key].values()
        )
    ranking = {}
    for label, desktop_stage in (
        ("desktop_pytorch_vs_android", left["production"]),
        ("desktop_onnx_vs_android", left["production_onnx"]),
    ):
        image_vectors = desktop_stage["image_embeddings"]
        device_image_vectors = right["production"]["image_embeddings"]
        query_ids = sorted(
            set(desktop_stage["text_embeddings"]) &
            set(right["production"]["text_embeddings"])
        )
        if not query_ids:
            raise NotVerified(f"{label} has no production text embedding to rank")
        if set(image_vectors) != set(device_image_vectors):
            raise NotVerified(f"{label} image candidate IDs differ")
        ranking[label] = {}
        for query_id in query_ids:
            desktop_rank = _ranked_ids(desktop_stage["text_embeddings"][query_id], image_vectors)
            device_rank = _ranked_ids(
                right["production"]["text_embeddings"][query_id], device_image_vectors,
            )
            # Rank only separated score boundaries; close scores are not evidence of
            # stable ordering even if both runtimes happen to choose the same order.
            ambiguous = any(
                abs(scores[index][1] - scores[index + 1][1]) <=
                thresholds["near_tie_cosine_margin"]
                for scores in (desktop_rank, device_rank)
                for index in range(len(scores) - 1)
            )
            top_k = min(thresholds["top_k"], len(desktop_rank))
            top_agreement = len(
                set(item[0] for item in desktop_rank[:top_k]) &
                set(item[0] for item in device_rank[:top_k])
            ) / top_k
            desktop_ids = [item[0] for item in desktop_rank]
            device_ids = [item[0] for item in device_rank]
            rank_delta = sum(
                abs(desktop_ids.index(identifier) - device_ids.index(identifier))
                for identifier in desktop_ids
            ) / len(desktop_ids)
            ranking[label][query_id] = {
                "desktop_top_k": desktop_ids[:top_k],
                "android_top_k": device_ids[:top_k],
                "top_k_agreement": top_agreement,
                "mean_rank_delta": rank_delta,
                "status": "AMBIGUOUS_NEAR_TIE" if ambiguous else (
                    "PASS" if top_agreement >= thresholds["minimum_top_k_agreement"] else "FAIL"
                ),
            }
            passed = passed and not ambiguous and top_agreement >= thresholds["minimum_top_k_agreement"]
    return {
        "schema": "fotoatlas.model-parity-report.v1",
        "status": "PASS_WITH_SUPPLIED_EVIDENCE" if passed else "FAIL",
        "identity": identity,
        "contract": CONTRACT,
        "contract_sha256": CONTRACT_SHA256,
        "metrics": metrics,
        "production_input_metrics": input_metrics,
        "tokenizer_comparison": tokenizer_comparison,
        "ranking": ranking,
        "verification_note": (
            "This report compares supplied evidence only. It does not prove provenance, "
            "license rights, semantic quality, or shared-cache compatibility."
        ),
    }


def _synthetic_images() -> list[dict]:
    cases = []
    for name, width, height, mode, orientation in (
        ("landscape_odd", 91, 53, "RGB", 1),
        ("portrait_odd", 55, 89, "RGB", 1),
        ("large_landscape", 641, 383, "RGB", 1),
        ("alpha_png", 61, 37, "RGBA", 1),
        ("grayscale_png", 35, 67, "L", 1),
        ("exif_rotate_90", 83, 47, "RGB", 6),
        ("exif_rotate_270", 47, 83, "RGB", 8),
    ):
        image = Image.new(mode, (width, height))
        pixels = image.load()
        for y in range(height):
            for x in range(width):
                value = (x * 17 + y * 31 + x * y) % 256
                color = (value, (value * 3 + 7) % 256, (value * 7 + 19) % 256)
                pixels[x, y] = (*color, (x * 11 + y * 13) % 256) if mode == "RGBA" else (
                    value if mode == "L" else color
                )
        payload = __import__("io").BytesIO()
        if name.startswith("exif_"):
            exif = Image.Exif()
            exif[274] = orientation
            image.save(payload, format="JPEG", quality=95, subsampling=0, exif=exif)
            extension = "jpg"
        elif mode == "RGBA":
            image.save(payload, format="PNG")
            extension = "png"
        elif mode == "L":
            image.save(payload, format="PNG")
            extension = "png"
        else:
            image.save(payload, format="PNG")
            extension = "png"
        cases.append({
            "id": name,
            "format": extension,
            "width": width,
            "height": height,
            "orientation": orientation,
            "base64": base64.b64encode(payload.getvalue()).decode("ascii"),
        })
    return cases


def _fixture_content_sha256(value: dict) -> str:
    digest = hashlib.sha256()

    def add_text(text: str) -> None:
        raw = text.encode("utf-8")
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)

    add_text(value["schema"])
    add_text(value["contract_sha256"])
    for image in value["images"]:
        add_text(image["id"])
        add_text(image["format"])
        digest.update(int(image["width"]).to_bytes(4, "big"))
        digest.update(int(image["height"]).to_bytes(4, "big"))
        digest.update(int(image["orientation"]).to_bytes(4, "big"))
        raw = base64.b64decode(image["base64"], validate=True)
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    for text in value["texts"]:
        add_text(text["id"])
        add_text(text["text"])
    add_text("direct-inputs.v1")
    return digest.hexdigest()


def build_inputs() -> dict:
    texts = [
        {"id": "html_entities", "text": "A &amp; B <b>café</b>"},
        {"id": "unicode_punctuation", "text": "Été 中文 — naïve, déjà vu!"},
        {"id": "whitespace", "text": "  tabs\tand\nmultiple   spaces?! "},
        {"id": "context_boundary", "text": "parity " * 77},
        {"id": "blank_invalid", "text": "   "},
    ]
    value = {
        "schema": "fotoatlas.model-parity-inputs.v1",
        "contract_sha256": CONTRACT_SHA256,
        "images": _synthetic_images(),
        "texts": texts,
        "direct_inputs": {
            "image_shape": [1, 3, 224, 224],
            "image_channels": [0.2, 0.4, 0.8],
            "token_ids": [49406, 320, 1125, 49407] + [0] * 73,
            "token_shape": [1, 77],
        },
    }
    value["fixture_sha256"] = _fixture_content_sha256(value)
    return value


def validate_inputs(inputs: dict) -> None:
    if not isinstance(inputs, dict) or inputs.get("schema") != "fotoatlas.model-parity-inputs.v1":
        raise NotVerified("synthetic inputs are missing or use an unsupported schema")
    images = inputs.get("images")
    if not isinstance(images, list) or any(
        not isinstance(image, dict) or image.get("format") not in SUPPORTED_FIXTURE_IMAGE_FORMATS
        for image in images
    ):
        raise NotVerified("synthetic fixture uses an unsupported image format")
    recorded_digest = inputs.get("fixture_sha256")
    if recorded_digest != _fixture_content_sha256(inputs):
        raise NotVerified("synthetic input fixture digest does not match its contents")
    if inputs.get("contract_sha256") != CONTRACT_SHA256 or inputs != build_inputs():
        raise NotVerified("input file is not the canonical generated synthetic fixture set")


def _require_parity_dependencies():
    try:
        import onnxruntime
        import open_clip
        import torch
        from safetensors.torch import load_file
    except ImportError as error:
        raise NotVerified(
            "install the optional parity dependencies before running desktop-evidence; "
            "the harness never installs or downloads weights"
        ) from error
    versions = {
        "open_clip_torch": importlib.metadata.version("open_clip_torch"),
        "onnxruntime": onnxruntime.__version__,
        "torch": torch.__version__.split("+")[0],
    }
    expected = {
        "open_clip_torch": exporter.OPEN_CLIP_VERSION,
        "onnxruntime": "1.20.0",
        "torch": exporter.TORCH_VERSION,
    }
    if versions != expected:
        raise NotVerified("desktop runtime versions do not match the canonical contract")
    return torch, open_clip, onnxruntime, load_file, versions


def build_desktop_evidence(
    checkpoint: Path,
    bundle: Path,
    inputs: dict,
    identity: dict,
) -> dict:
    torch, open_clip, onnxruntime, load_file, versions = _require_parity_dependencies()
    try:
        import numpy as np
        from visual_atlas.embeddings.base import l2_normalize
        from visual_atlas.imaging import load_for_embedding
    except ImportError as error:
        raise NotVerified("desktop Fotoatlas preprocessing dependencies are unavailable") from error

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with tempfile.TemporaryDirectory(prefix="fotoatlas-parity-model-") as snapshot_dir:
        checkpoint_snapshot = Path(snapshot_dir) / "checkpoint.safetensors"
        bundle_snapshot = Path(snapshot_dir) / "model.zip"
        checkpoint_digest = _snapshot_file(checkpoint, checkpoint_snapshot, exporter.MAX_CHECKPOINT_BYTES)
        bundle_digest = _snapshot_file(bundle, bundle_snapshot, exporter.MAX_BUNDLE_BYTES)
        if (checkpoint_digest != identity["checkpoint_sha256"] or
                bundle_digest != identity["bundle_sha256"]):
            raise NotVerified("local model files changed after identity validation")
        evidence = _build_desktop_evidence_snapshot(
            checkpoint_snapshot, bundle_snapshot, inputs, identity, torch, open_clip,
            onnxruntime, load_file, versions, np, l2_normalize, load_for_embedding,
        )
    return evidence


def _build_desktop_evidence_snapshot(
    checkpoint: Path,
    bundle: Path,
    inputs: dict,
    identity: dict,
    torch,
    open_clip,
    onnxruntime,
    load_file,
    versions: dict,
    np,
    l2_normalize,
    load_for_embedding,
) -> dict:
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained=None, precision="fp32", device="cpu",
        image_interpolation="bilinear", image_resize_mode="shortest",
    )
    model.load_state_dict(load_file(str(checkpoint), device="cpu"), strict=True)
    model.eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32", clean="lower")
    with zipfile.ZipFile(bundle) as archive:
        image_bytes = archive.read("image.onnx")
        text_bytes = archive.read("text.onnx")
        manifest = json.loads(archive.read("manifest.json"))
    options = onnxruntime.SessionOptions()
    options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    image_session = onnxruntime.InferenceSession(
        image_bytes, sess_options=options, providers=["CPUExecutionProvider"],
    )
    text_session = onnxruntime.InferenceSession(
        text_bytes, sess_options=options, providers=["CPUExecutionProvider"],
    )

    def normalized(values):
        result = l2_normalize(np.asarray(values, dtype=np.float32).reshape(1, -1))[0]
        return [float(value) for value in result]

    def run_torch_image(tensor):
        with torch.inference_mode():
            result = model.encode_image(torch.from_numpy(np.asarray(tensor, dtype=np.float32)).reshape(1, 3, 224, 224))
        return normalized(result.cpu().numpy())

    def run_torch_text(tokens):
        with torch.inference_mode():
            result = model.encode_text(torch.tensor([tokens], dtype=torch.int64))
        return normalized(result.cpu().numpy())

    def run_onnx_image(tensor):
        output = image_session.run(
            [manifest["image_output"]],
            {manifest["image_input"]: np.asarray(tensor, dtype=np.float32).reshape(1, 3, 224, 224)},
        )[0]
        return normalized(output)

    def run_onnx_text(tokens):
        output = text_session.run(
            [manifest["text_output"]],
            {manifest["text_input"]: np.asarray([tokens], dtype=np.int64)},
        )[0]
        return normalized(output)

    direct = inputs["direct_inputs"]
    direct_tensor = [
        float(direct["image_channels"][index // (224 * 224)])
        for index in range(3 * 224 * 224)
    ]
    direct_tokens = direct["token_ids"]
    direct_pt = {
        "image_embeddings": {"direct_image": run_torch_image(direct_tensor)},
        "text_embeddings": {"direct_text": run_torch_text(direct_tokens)},
    }
    direct_onnx = {
        "image_embeddings": {"direct_image": run_onnx_image(direct_tensor)},
        "text_embeddings": {"direct_text": run_onnx_text(direct_tokens)},
    }

    production_tensors = {}
    production_tokens = {}
    production_pt = {"image_embeddings": {}, "text_embeddings": {}}
    production_onnx = {"image_embeddings": {}, "text_embeddings": {}}
    with tempfile.TemporaryDirectory(prefix="fotoatlas-parity-fixtures-") as temporary:
        for case in inputs["images"]:
            path = Path(temporary) / f"{case['id']}.{case['format']}"
            path.write_bytes(base64.b64decode(case["base64"], validate=True))
            image = load_for_embedding(str(path))
            tensor = preprocess(image).to(dtype=torch.float32).contiguous().numpy()
            flat = [float(value) for value in tensor.reshape(-1)]
            production_tensors[case["id"]] = flat
            production_pt["image_embeddings"][case["id"]] = run_torch_image(flat)
            production_onnx["image_embeddings"][case["id"]] = run_onnx_image(flat)

    for case in inputs["texts"]:
        case_id = case["id"]
        try:
            tokens = tokenizer([case["text"]])[0].tolist()
            production_tokens[case_id] = {
                "status": "encoded",
                "tokens": [int(token) for token in tokens],
            }
            production_pt["text_embeddings"][case_id] = run_torch_text(tokens)
            production_onnx["text_embeddings"][case_id] = run_onnx_text(tokens)
        except Exception:
            production_tokens[case_id] = {"status": "rejected"}

    return {
        "schema": EVIDENCE_VERSION,
        "runtime_kind": "desktop",
        "runtime": versions,
        "contract_sha256": CONTRACT_SHA256,
        "fixture_sha256": inputs["fixture_sha256"],
        "checkpoint_sha256": identity["checkpoint_sha256"],
        "bundle_sha256": identity["bundle_sha256"],
        "manifest_sha256": identity["manifest_sha256"],
        "android_profile_hash": identity["android_profile_hash"],
        "provenance_sha256": identity["provenance_sha256"],
        "license_expression": identity["license_expression"],
        "direct_inputs": direct,
        "production_inputs": {
            "image_tensors": production_tensors,
            "token_ids": production_tokens,
        },
        "direct": direct_pt,
        "onnx": direct_onnx,
        "production": production_pt,
        "production_onnx": production_onnx,
    }


def _read_evidence(path: Path | None) -> dict:
    if path is None:
        raise NotVerified("required local evidence file is missing")
    if path.is_symlink() or not path.is_file():
        raise NotVerified("evidence file is missing or exceeds the size limit")
    try:
        with path.open("rb") as stream:
            raw = stream.read(MAX_REPORT_BYTES + 1)
        if len(raw) > MAX_REPORT_BYTES:
            raise NotVerified("evidence file is missing or exceeds the size limit")
        value = json.loads(raw.decode("utf-8"))
        if not isinstance(value, dict):
            raise NotVerified("evidence file must contain a JSON object")
        return value
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as error:
        raise NotVerified("evidence file is invalid JSON") from error


def _write_json(path: Path, value: dict) -> None:
    data = canonical_json(value) + b"\n"
    if len(data) > MAX_REPORT_BYTES:
        raise NotVerified("result exceeds the size limit")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.",
                                         suffix=".tmp", delete=False) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(data)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def synthetic_contract() -> dict:
    return {"contract": CONTRACT, "contract_sha256": CONTRACT_SHA256}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    contract_parser = subparsers.add_parser("contract", help="print the canonical execution contract")
    contract_parser.add_argument("--output", type=Path)
    prepare_parser = subparsers.add_parser("prepare", help="write deterministic synthetic inputs for local runtimes")
    prepare_parser.add_argument("--output", type=Path, required=True)
    desktop_parser = subparsers.add_parser("desktop-evidence", help="run pinned local PyTorch and ONNX CPU inference")
    desktop_parser.add_argument("--checkpoint", type=Path)
    desktop_parser.add_argument("--bundle", type=Path)
    desktop_parser.add_argument("--checkpoint-sha256")
    desktop_parser.add_argument("--bundle-sha256")
    desktop_parser.add_argument("--provenance-url")
    desktop_parser.add_argument("--license-expression")
    desktop_parser.add_argument("--license-reviewed", action="store_true")
    desktop_parser.add_argument("--inputs", type=Path)
    desktop_parser.add_argument("--output", type=Path, default=Path("desktop-evidence.json"))
    compare_parser = subparsers.add_parser("compare", help="validate local model inputs and compare exported evidence")
    compare_parser.add_argument("--checkpoint", type=Path)
    compare_parser.add_argument("--bundle", type=Path)
    compare_parser.add_argument("--checkpoint-sha256")
    compare_parser.add_argument("--bundle-sha256")
    compare_parser.add_argument("--provenance-url")
    compare_parser.add_argument("--license-expression")
    compare_parser.add_argument("--license-reviewed", action="store_true")
    compare_parser.add_argument("--inputs", type=Path)
    compare_parser.add_argument("--desktop-evidence", type=Path)
    compare_parser.add_argument("--android-evidence", type=Path)
    compare_parser.add_argument("--output", type=Path, default=Path("parity-report.json"))
    args = parser.parse_args(argv)
    if args.command == "contract":
        output = canonical_json(synthetic_contract()) + b"\n"
        if args.output:
            args.output.write_bytes(output)
        else:
            sys.stdout.buffer.write(output)
        return 0
    if args.command == "prepare":
        _write_json(args.output, build_inputs())
        return 0
    if args.command == "desktop-evidence":
        try:
            identity = validate_model_inputs(
                args.checkpoint, args.bundle,
                expected_checkpoint_sha256=args.checkpoint_sha256,
                expected_bundle_sha256=args.bundle_sha256,
                provenance_url=args.provenance_url,
                license_expression=args.license_expression,
                license_reviewed=args.license_reviewed,
            )
            inputs = _read_evidence(args.inputs)
            validate_inputs(inputs)
            evidence = build_desktop_evidence(args.checkpoint, args.bundle, inputs, identity)
            _write_json(args.output, evidence)
            print("Desktop PyTorch and desktop ONNX evidence written")
            return 0
        except NotVerified as error:
            _write_json(args.output, {
                "schema": EVIDENCE_VERSION,
                "status": "NOT VERIFIED",
                "reason": str(error),
                "contract_sha256": CONTRACT_SHA256,
            })
            print("NOT VERIFIED")
            return 2
        except Exception:
            _write_json(args.output, {
                "schema": EVIDENCE_VERSION,
                "status": "NOT VERIFIED",
                "reason": "local runtime or evidence validation failed",
                "contract_sha256": CONTRACT_SHA256,
            })
            print("NOT VERIFIED")
            return 2
    if args.command == "compare":
        try:
            identity = validate_model_inputs(
                args.checkpoint, args.bundle,
                expected_checkpoint_sha256=args.checkpoint_sha256,
                expected_bundle_sha256=args.bundle_sha256,
                provenance_url=args.provenance_url,
                license_expression=args.license_expression,
                license_reviewed=args.license_reviewed,
            )
            inputs = _read_evidence(args.inputs)
            validate_inputs(inputs)
            identity["fixture_sha256"] = inputs["fixture_sha256"]
            report = compare_adapters(
                FileEvidenceAdapter(args.desktop_evidence),
                FileEvidenceAdapter(args.android_evidence),
                identity,
            )
            _write_json(args.output, report)
            print(report["status"])
            return 0 if report["status"] == "PASS_WITH_SUPPLIED_EVIDENCE" else 1
        except NotVerified as error:
            report = {
                "schema": "fotoatlas.model-parity-report.v1",
                "status": "NOT VERIFIED",
                "reason": str(error),
                "contract_sha256": CONTRACT_SHA256,
            }
            _write_json(args.output, report)
            print("NOT VERIFIED")
            return 2
        except Exception:
            _write_json(args.output, {
                "schema": "fotoatlas.model-parity-report.v1",
                "status": "NOT VERIFIED",
                "reason": "local evidence validation failed",
                "contract_sha256": CONTRACT_SHA256,
            })
            print("NOT VERIFIED")
            return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
