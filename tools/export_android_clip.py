#!/usr/bin/env python3
"""Export a user-provided OpenCLIP ViT-B-32 checkpoint to an Android-only bundle."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import urlparse

PROFILE = "fotoatlas.android-onnx.v1"
MODEL_ID = "open_clip:ViT-B-32:laion2b_s34b_b79k"
EXPORTER_VERSION = "fotoatlas-android-export/1.0.0"
OPEN_CLIP_VERSION = "2.24.0"
TORCH_VERSION = "2.10.0"
ONNX_VERSION = "1.21.0"
MAX_CHECKPOINT_BYTES = 1024**3
MAX_ARTIFACT_BYTES = 512 * 1024**2
MAX_BUNDLE_BYTES = 1024**3
ARTIFACTS = ("image.onnx", "text.onnx", "vocab.json", "merges.txt")
ANDROID_IMAGE_PROFILE = "rgb-white-short-edge-bilinear-center-crop-mean-std-v1"
ANDROID_TOKENIZER_PROFILE = "fotoatlas.byte-bpe-lowercase-whitespace-v1"
ANDROID_TEXT_NORMALIZATION = "unicode-lowercase-whitespace-delimited-v1"
MAX_CHECKSUM_FILE_BYTES = 4096


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def snapshot_checkpoint(source: Path, destination: Path) -> str:
    digest = hashlib.sha256()
    total = 0
    with source.open("rb") as input_stream, destination.open("xb") as output_stream:
        while block := input_stream.read(1024 * 1024):
            total += len(block)
            if total > MAX_CHECKPOINT_BYTES:
                raise ValueError("Checkpoint exceeds the exporter size limit")
            digest.update(block)
            output_stream.write(block)
    return digest.hexdigest()


def build_manifest(
    artifacts: dict[str, bytes],
    *,
    source_sha256: str,
    source_url: str,
    license_expression: str,
    dimensions: int,
    context_length: int,
    input_size: int,
    mean: list[float],
    std: list[float],
    start_token: int,
    end_token: int,
    pad_token: int,
    torch_version: str,
) -> bytes:
    if set(artifacts) != set(ARTIFACTS):
        raise ValueError("Exporter artifact set does not match the Android profile")
    validate_export_metadata(source_url, license_expression)
    if len(source_sha256) != 64 or any(c not in "0123456789abcdef" for c in source_sha256):
        raise ValueError("Invalid checkpoint SHA-256")
    if (dimensions, context_length, input_size) != (512, 77, 224):
        raise ValueError("Checkpoint architecture does not match the declared ViT-B-32 profile")
    manifest = {
        "profile": PROFILE,
        "model_id": MODEL_ID,
        "name": "OpenCLIP ViT-B-32 laion2b_s34b_b79k",
        "version": f"open_clip_torch {OPEN_CLIP_VERSION}; torch {torch_version}; opset 17",
        "checkpoint_sha256": source_sha256,
        "source_url": source_url,
        "license_expression": license_expression.strip(),
        "exporter": EXPORTER_VERSION,
        "open_clip_version": OPEN_CLIP_VERSION,
        "torch_version": torch_version,
        "onnx_version": ONNX_VERSION,
        "opset": 17,
        "image_preprocessing": ANDROID_IMAGE_PROFILE,
        "image_loader_profile": "android-bitmapfactory-sampled-exif-transpose-v1",
        "tokenizer_profile": ANDROID_TOKENIZER_PROFILE,
        "text_normalization": ANDROID_TEXT_NORMALIZATION,
        "embedding_dimensions": dimensions,
        "image_input": "pixels",
        "image_output": "image_embedding",
        "image_shape": [1, 3, input_size, input_size],
        "text_input": "tokens",
        "text_output": "text_embedding",
        "text_shape": [1, context_length],
        "context_length": context_length,
        "start_token": start_token,
        "end_token": end_token,
        "pad_token": pad_token,
        "input_size": input_size,
        "mean": mean,
        "std": std,
        "sha256": {name: hashlib.sha256(artifacts[name]).hexdigest() for name in ARTIFACTS},
    }
    return (json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def validate_export_metadata(source_url: str, license_expression: str) -> None:
    parsed_url = urlparse(source_url)
    if (parsed_url.scheme != "https" or not parsed_url.hostname or
            parsed_url.username is not None or parsed_url.password is not None or
            parsed_url.query or parsed_url.fragment):
        raise ValueError("Source reference must be a public HTTPS URL without credentials, query, or fragment")
    if (not license_expression.strip() or len(license_expression) > 128 or
            any(ord(character) < 32 or ord(character) == 127 for character in license_expression)):
        raise ValueError("A reviewed model license expression is required")


def parse_sha256_sidecar(contents: bytes, checkpoint_name: str) -> str:
    if len(contents) > MAX_CHECKSUM_FILE_BYTES:
        raise ValueError("Checksum file exceeds the size limit")
    try:
        lines = contents.decode("ascii").splitlines()
    except UnicodeDecodeError as error:
        raise ValueError("Checksum file must contain ASCII SHA-256 text") from error

    entries = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        match = re.fullmatch(r"([0-9a-fA-F]{64})(?:[ \t]+\*?(.+))?", line)
        if not match:
            raise ValueError("Checksum file must contain SHA-256 entries")
        digest, name = match.groups()
        entries.append((digest.lower(), name))

    matching = [
        digest for digest, name in entries
        if name is not None and name.replace("\\", "/").rsplit("/", 1)[-1] == checkpoint_name
    ]
    if not matching and len(entries) == 1 and entries[0][1] is None:
        matching = [entries[0][0]]
    if len(matching) != 1:
        raise ValueError("Checksum file must identify exactly one matching checkpoint")
    return matching[0]


def guided_export() -> int:
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, simpledialog
    except Exception as error:
        print(f"The guided exporter requires tkinter: {type(error).__name__}")
        return 2

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        if not messagebox.askokcancel(
            "Offline Fotoatlas model export",
            "This creates an Android-only model package from files already on this computer. "
            "No checkpoint is downloaded or uploaded. Provenance and license are declarations, "
            "not independently verified by Fotoatlas.",
        ):
            return 0
        checkpoint = filedialog.askopenfilename(
            title="Choose the locally available OpenCLIP .safetensors checkpoint",
            filetypes=[("Safetensors checkpoint", "*.safetensors")],
        )
        if not checkpoint:
            return 0
        checksum_path = filedialog.askopenfilename(
            title="Choose an independently obtained SHA-256 checksum file",
            filetypes=[("SHA-256 checksum", "*.sha256 *.txt"), ("Text files", "*.txt")],
        )
        if not checksum_path:
            return 0
        checksum_file = Path(checksum_path)
        if checksum_file.stat().st_size > MAX_CHECKSUM_FILE_BYTES:
            raise ValueError("Checksum file exceeds the size limit")
        with checksum_file.open("rb") as checksum_stream:
            checksum_contents = checksum_stream.read(MAX_CHECKSUM_FILE_BYTES + 1)
        checkpoint_sha256 = parse_sha256_sidecar(checksum_contents, Path(checkpoint).name)
        if not messagebox.askyesno(
            "Verify checkpoint fingerprint",
            "Checkpoint SHA-256:\n"
            f"{checkpoint_sha256}\n\n"
            "Did you independently verify this value against a trusted source? "
            "Selecting a checksum file alone does not establish trust.",
        ):
            return 0
        source_url = simpledialog.askstring(
            "Public provenance reference",
            "Enter a public HTTPS reference for the checkpoint. It is included in the package; "
            "do not include credentials, query parameters, fragments, or private identifiers.",
            parent=root,
        )
        if source_url is None:
            return 0
        license_expression = simpledialog.askstring(
            "Reviewed license expression",
            "Enter the license expression you reviewed. This is a user declaration, not a "
            "license determination by Fotoatlas.",
            parent=root,
        )
        if license_expression is None:
            return 0
        validate_export_metadata(source_url.strip(), license_expression)
        output = filedialog.asksaveasfilename(
            title="Save Android model package",
            defaultextension=".zip",
            filetypes=[("Fotoatlas Android model package", "*.zip")],
        )
        if not output:
            return 0
        if Path(output).exists() and not messagebox.askyesno(
            "Replace existing file?",
            "The selected destination already exists. Replace it only after a successful export?",
        ):
            return 0
        if not messagebox.askyesno(
            "Confirm export declarations",
            f"Checkpoint: {Path(checkpoint).name}\n"
            f"Checkpoint SHA-256: {checkpoint_sha256}\n"
            f"Provenance URL in package: {source_url.strip()}\n"
            f"License declaration in package: {license_expression.strip()}\n\n"
            "Have you independently reviewed the checkpoint origin, digest, and license rights?",
        ):
            return 0
        bundle_sha256 = export(argparse.Namespace(
            checkpoint=checkpoint,
            expected_checkpoint_sha256=checkpoint_sha256,
            source_url=source_url.strip(),
            license=license_expression.strip(),
            output=output,
        ))
        bundle_size = Path(output).stat().st_size
        messagebox.showinfo(
            "Android package ready",
            f"Package: {Path(output).name}\n"
            f"Size: {bundle_size} bytes\n"
            f"Package SHA-256: {bundle_sha256}\n\n"
            "The package SHA-256 is different from the checkpoint SHA-256. Transfer the ZIP "
            "and communicate this package fingerprint separately through a trusted channel. "
            "Android requires that independent package fingerprint before model activation.",
        )
        return 0
    except Exception as error:
        message = str(error)
        for selected_path in (locals().get("checkpoint"), locals().get("checksum_path"),
                              locals().get("output")):
            if selected_path:
                message = message.replace(str(selected_path), Path(selected_path).name)
        messagebox.showerror("Android model export failed", message)
        return 1
    finally:
        root.destroy()


def write_bundle(output: Path, artifacts: dict[str, bytes], manifest: bytes) -> str:
    files = {"manifest.json": manifest, **artifacts}
    if any(len(content) > MAX_ARTIFACT_BYTES for content in files.values()):
        raise ValueError("An artifact exceeds the Android import size limit; no quantized fallback is used")
    if sum(map(len, files.values())) > MAX_BUNDLE_BYTES:
        raise ValueError("Bundle exceeds the Android import size limit")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".fotoatlas-", suffix=".zip",
                                         delete=False) as temporary:
            temporary_path = Path(temporary.name)
        with zipfile.ZipFile(temporary_path, "w", compression=zipfile.ZIP_STORED) as bundle:
            for name in sorted(files):
                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = 0o100600 << 16
                info.compress_type = zipfile.ZIP_STORED
                bundle.writestr(info, files[name])
        if temporary_path.stat().st_size > MAX_BUNDLE_BYTES:
            raise ValueError("Bundle exceeds the Android import size limit")
        os.replace(temporary_path, output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return sha256_file(output)


class ImageEncoder:
    def __init__(self, model):
        self.model = model

    def __call__(self, image):
        return self.model.encode_image(image)


class TextEncoder:
    def __init__(self, model):
        self.model = model

    def __call__(self, tokens):
        return self.model.encode_text(tokens)


def export(args: argparse.Namespace) -> str:
    checkpoint = Path(args.checkpoint)
    validate_export_metadata(args.source_url, args.license)
    if checkpoint.suffix.lower() != ".safetensors" or not checkpoint.is_file():
        raise ValueError("Supply a local .safetensors checkpoint; downloads and pickle checkpoints are not supported")
    with tempfile.TemporaryDirectory(prefix="fotoatlas-android-checkpoint-") as temporary:
        snapshot = Path(temporary) / "checkpoint.safetensors"
        actual_checkpoint_hash = snapshot_checkpoint(checkpoint, snapshot)
        if actual_checkpoint_hash != args.expected_checkpoint_sha256.lower():
            raise ValueError("Checkpoint does not match the independently verified SHA-256")
        return _export_snapshot(args, snapshot, actual_checkpoint_hash)


def _export_snapshot(args: argparse.Namespace, checkpoint: Path, actual_checkpoint_hash: str) -> str:
    import onnx
    import open_clip
    import torch
    from safetensors.torch import load_file
    from open_clip.tokenizer import SimpleTokenizer

    if importlib.metadata.version("open_clip_torch") != OPEN_CLIP_VERSION:
        raise RuntimeError(f"Expected open_clip_torch {OPEN_CLIP_VERSION}")
    if torch.__version__.split("+")[0] != TORCH_VERSION:
        raise RuntimeError(f"Expected torch {TORCH_VERSION}")
    if onnx.__version__ != ONNX_VERSION:
        raise RuntimeError(f"Expected ONNX {ONNX_VERSION}")

    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-32",
        pretrained=None,
        precision="fp32",
        device="cpu",
        image_interpolation="bilinear",
        image_resize_mode="shortest",
    )
    state = load_file(str(checkpoint), device="cpu")
    model.load_state_dict(state, strict=True)
    model.eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32", clean="lower")
    if not isinstance(tokenizer, SimpleTokenizer):
        raise RuntimeError("The pinned profile requires OpenCLIP SimpleTokenizer")
    context_length = int(tokenizer.context_length)
    input_size = int(model.visual.image_size[0] if isinstance(model.visual.image_size, tuple)
                     else model.visual.image_size)
    dimensions = int(model.text_projection.shape[-1])
    if (input_size, dimensions, context_length) != (224, 512, 77):
        raise RuntimeError("Checkpoint architecture does not match the declared ViT-B-32 profile")
    preprocess = model.visual.preprocess_cfg
    mean = [float(value) for value in preprocess["mean"]]
    std = [float(value) for value in preprocess["std"]]
    expected_mean = [0.48145466, 0.4578275, 0.40821073]
    expected_std = [0.26862954, 0.26130258, 0.27577711]
    if any(abs(actual - expected) > 1e-7 for actual, expected in zip(mean, expected_mean)) or \
            any(abs(actual - expected) > 1e-7 for actual, expected in zip(std, expected_std)):
        raise RuntimeError("Checkpoint preprocessing metadata differs from the declared profile")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        temp = Path(temporary)
        image_path = temp / "image.onnx"
        text_path = temp / "text.onnx"
        with torch.inference_mode():
            torch.onnx.export(
                ImageEncoder(model),
                torch.zeros(1, 3, input_size, input_size, dtype=torch.float32),
                image_path,
                input_names=["pixels"],
                output_names=["image_embedding"],
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )
            torch.onnx.export(
                TextEncoder(model),
                torch.zeros(1, context_length, dtype=torch.int64),
                text_path,
                input_names=["tokens"],
                output_names=["text_embedding"],
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )
        onnx.checker.check_model(str(image_path))
        onnx.checker.check_model(str(text_path))
        tokenizer_vocab = json.dumps(
            tokenizer.encoder, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
        merges = ["#version: 0.2"]
        merges.extend(" ".join(pair) for pair, _ in sorted(tokenizer.bpe_ranks.items(), key=lambda item: item[1]))
        artifact_data = {
            "image.onnx": image_path.read_bytes(),
            "text.onnx": text_path.read_bytes(),
            "vocab.json": tokenizer_vocab,
            "merges.txt": ("\n".join(merges) + "\n").encode(),
        }
        manifest = build_manifest(
            artifact_data,
            source_sha256=actual_checkpoint_hash,
            source_url=args.source_url,
            license_expression=args.license,
            dimensions=dimensions,
            context_length=context_length,
            input_size=input_size,
            mean=mean,
            std=std,
            start_token=int(tokenizer.sot_token_id),
            end_token=int(tokenizer.eot_token_id),
            pad_token=0,
            torch_version=TORCH_VERSION,
        )
        return write_bundle(output, artifact_data, manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guided", action="store_true", help="Open native file choosers and export prompts")
    parser.add_argument("--checkpoint", help="Local, reviewed .safetensors checkpoint")
    parser.add_argument("--expected-checkpoint-sha256")
    parser.add_argument("--source-url", help="Public HTTPS provenance URL; never fetched by this tool")
    parser.add_argument("--license", dest="license",
                        help="License expression independently reviewed by the operator")
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.guided:
        raise SystemExit(guided_export())
    if not all((args.checkpoint, args.expected_checkpoint_sha256, args.source_url, args.license, args.output)):
        parser.error("the non-guided mode requires --checkpoint, --expected-checkpoint-sha256, "
                     "--source-url, --license, and --output")
    digest = export(args)
    print(f"Bundle SHA-256: {digest}")
    print(f"Bundle bytes: {Path(args.output).stat().st_size}")


if __name__ == "__main__":
    main()
