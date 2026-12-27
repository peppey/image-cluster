# Android

The `app/` module is a standalone native Kotlin app. It does not use the desktop
HTTP server or a WebView and requests no broad storage permission. Android's
document picker grants read access only to the files/folders the user selects.
The app stores its index in its private SQLite
database and never modifies selected originals. Source identifiers are stable
hashes of their persisted document URI; URI values and file names are not written
to application logs. This is a device/provider-local handle, not a portable NAS
identity. SAF does not reliably identify whether a selected URI is physically
local or remote.

The app has no cloud service and does not send photo, name, face, or credential
data to an Internet service. It declares Android's `INTERNET` permission solely
for the explicitly configured, native SMB2/3 LAN client; this permission is
also required for that LAN socket. It does not enable model downloads or any
other Internet service. A selected Android document provider may itself use a
network, which Fotoatlas cannot detect or prevent.
The separate “Netzwerk/NAS-Anbieter” picker is only a user-intent entry point
to Android's SAF provider picker; Fotoatlas cannot verify that an SAF provider
is a NAS or that it is remote. SMB connections stay on TCP port 445 and require
SMB 2.1 or newer dialects; SMB 1 and automatic protocol-downgrade fallbacks are
not configured.

An SMB source is explicitly entered as host, share, optional bounded root,
domain, and username. The password is entered once and encrypted in app-private
storage using an AES-GCM key kept in Android Keystore. The source URI stores no
password and is shown only as a stable local catalog key. SMB listing and reads
are bounded, recursively traverse at most 64 levels and 50,000 entries, limit
files to 256 MiB, use read-only operations, 10-second transport/transact
timeouts, and preserve all existing catalog rows unless a complete scan
succeeded. Lost connectivity, bad credentials, cancellation, or incomplete reads
produce errors and never prune the source.

## Current scope

The Android app supports selecting individual images or a folder tree,
read-only incremental indexing with bounded SHA-256 reads, cancellation, local
filename filtering, a modified-year filter, and a thumbnail/detail grid. When a
provider supplies size and modification time, unchanged items are skipped;
otherwise the app hashes the content. Index updates are committed per image so
interruption preserves completed work.
After a complete, error-free source scan, entries no longer present in that
source are removed from the local catalog. Cancellation, traversal limits,
permission loss, and provider or file errors preserve existing entries.
The Android database is independent of the desktop database.
Users can select an ONNX model package through the document picker; its provider
may be remote, but the app never fetches models itself. Before import, the app
copies the bounded archive into private staging, calculates and displays its
actual byte size and ZIP SHA-256, and shows manifest values as unverified
declarations. The user must enter that package SHA-256 from an independently
trusted channel and explicitly accept that the ONNX graphs will be executed.
Import then uses the same private snapshot, validates a strict versioned
manifest, checks hashes for every model/tokenizer artifact and supported fixed
tensor shapes, and runs image- and text-encoder smoke inference before
activation. A fingerprint match establishes byte equality only; it does not
prove model provenance, license rights, or safety. Image vectors are normalized float32 values stored in the
app-private SQLite database, keyed by photo SHA-256 and the complete model
profile hash. Re-indexing fills missing vectors for unchanged catalog entries.
Text search runs the selected text encoder and ranks all matching stored
vectors (up to 10,000 candidates) by normalized cosine similarity before
displaying at most 60 results.
The full home view scrolls vertically, the gallery column count adapts to
available width, invalid years are reported, and the current filename/year
filters also constrain cluster candidates. The active model and embedding
coverage remain visible. Model import shows a spinner and can be cancelled
during the bounded preview, archive extraction, and validation; provider reads
and a running ONNX call may not stop immediately after cancellation.

An imported package is a ZIP with exactly these entries:
`manifest.json`, `image.onnx`, `text.onnx`, `vocab.json`, and `merges.txt`.
The manifest must declare `profile: "fotoatlas.android-onnx.v1"`,
`image_preprocessing: "rgb-white-short-edge-bilinear-center-crop-mean-std-v1"`,
`tokenizer_profile: "fotoatlas.byte-bpe-lowercase-whitespace-v1"`, and
`text_normalization: "unicode-lowercase-whitespace-delimited-v1"`, plus input/output
tensor names and fixed shapes, embedding dimension, context length, token IDs,
input size, RGB mean/std, and SHA-256 values of all four artifacts. Both graphs
must have one input and the declared float32 output shape. These names identify
an Android-specific preprocessing/tokenization contract; they do not establish
parity with desktop OpenCLIP transforms or a particular published CLIP
checkpoint. Text uses ROOT-locale lowercase, Unicode-word/punctuation
separation, UTF-8 byte-to-Unicode mapping, BPE merges with `</w>`, then the
declared start/end/pad tokens. It does not apply desktop `ftfy` or HTML cleanup.
The guided desktop exporter is provided at `tools/export_android_clip.py`. From
the repository checkout, install the pinned optional export dependencies and
open native file choosers with:

```bash
python -m pip install -e '.[android-export]'
python tools/export_android_clip.py --guided
```

The guide selects an already available `.safetensors` checkpoint, an
independently obtained checksum sidecar, and an output ZIP without requiring
absolute paths to be typed. It asks the operator to confirm the checkpoint
digest, provenance reference, and reviewed license. The provenance URL and
license expression are included as declarations, not independently verified
facts; URLs containing credentials, query strings, or fragments are rejected.
No model is downloaded or uploaded. The result shows the ZIP size and ZIP
SHA-256, which differ from the checkpoint SHA-256; transfer the package
fingerprint separately through a trusted channel for Android import. Existing
destinations require an explicit replacement confirmation.

The exporter accepts
only an operator-supplied `.safetensors` OpenCLIP checkpoint, requires a
separately verified checkpoint SHA-256, HTTPS provenance reference, and a
license expression entered by the operator, and does not download model data.
Its optional dependencies are version-pinned by the `android-export` extra.
The exporter rejects model metadata outside the declared ViT-B-32 dimensions,
input size, tokenizer context, and normalization profile; it emits image and
text ONNX graphs, tokenizer files, per-file hashes, and a deterministic,
bounded archive. Those manifest provenance fields are declarations, not
independent proof of checkpoint origin, license rights, or package integrity.
The shared synthetic fixture at
`app/src/test/resources/android_clip_profile_v1.json` exercises Android text
tokens, pixel normalization, and synthetic text/image embedding ranking in both
the Python exporter tests and Android JVM tests. It is not a real-model
embedding parity fixture: the desktop OpenCLIP transform/tokenizer and the
Android profile are different. The fixture also specifies identical float32
image tensors and int64 token IDs for the existing test-only ONNX graphs. The
JVM test compares their normalized outputs and ranking with an independent
Python arithmetic reference. The synthetic graphs average constant channels
and slice token IDs; they are not CLIP. The fixture's maximum absolute error
limit of `1e-5` and cosine minimum of `0.99999` are plumbing tolerances for
these small float32 operations, not validated real-model thresholds. Full
ranking and top-1 must agree for the deliberately separated scores. This
does not test Android bitmap decoding, a device runtime, or end-to-end
desktop/Android image and text parity.

**Real checkpoint and device parity: NOT VERIFIED.** No canonical fingerprint
of a verified checkpoint and complete desktop/Android execution contract has
been established. In particular, a declared checkpoint hash or model ID is
not independent proof of provenance or licensing. For a future optional
real-checkpoint parity run, use only an
independently licensed and verified local checkpoint, export with the exact
pinned `android-export` dependencies, and feed the same generated non-private
pixel tensor and text-token inputs to the pinned desktop PyTorch model and the
imported Android ONNX model. Record the checkpoint/package digests, runtime
versions, maximum embedding error, cosine similarity, and top-k ranking
agreement; do not enable shared-cache reuse unless the complete profile and
numerical/ranking parity are independently demonstrated. The next actual test
must also independently exercise the production image decoding/EXIF/RGB,
resize/crop and normalization paths and text cleanup/Unicode/HTML/tokenization
paths on generated edge cases, including invalid and context-boundary inputs.
Capture the exact transforms, token IDs, tensor dtype and dimensions, runtime
versions and execution settings alongside the independently verified
checkpoint and tokenizer artifact digests. This protocol has not been run
with real weights, and no production parity is claimed.

The exported Android profile remains distinct from desktop OpenCLIP: Android's
text cleanup, image decoding/resampling, and preprocessing have not passed
embedding or ranking parity tests. The exporter has not yet been validated with
a real licensed checkpoint, and no weights are included or automatically
downloaded. Therefore it is an offline export tool, not a verified production
model delivery; no production semantic quality or parity is claimed.
The fingerprint is an explicit user-supplied trust decision, not a signature
or a repository-maintained allowlist. Import only from independently trusted
sources: ONNX graphs are native-runtime inputs and this app does not yet enforce
comprehensive limits on internal graph memory or compute. Inference uses
sequential execution with one intra-/inter-op thread, but a malicious trusted
graph can still exhaust device resources.

Cluster browsing is an explicitly heuristic connected-component grouping of
cosine-similar image vectors, limited to the first 400 matching catalog images.
The Android UI shows a native two-dimensional landscape of deterministic,
non-overlapping organic islands, with cluster count labels and tap-to-gallery
drilldown. Island positions use a deterministic two-dimensional projection of
the existing normalized cluster-center vectors, so cosine-similar cluster
centers tend to be closer; positions are approximate navigation coordinates,
not a desktop similarity projection or a similarity score. Collision-safe
packing and a regular-grid fallback keep islands separated for invalid,
degenerate, identical, or dense center data. Membership and grouping thresholds
still come only from the existing local profile vectors and connected-component
algorithm. A labeled
group list remains available and is the default when Android touch exploration
(screen reader) is active. Single/unclustered vectors remain accessible from a
separate gallery action. Empty groups and a missing active model have distinct
messages. This is not desktop clustering parity and does not label people or
topics; persistent cluster layouts and incremental work scheduling are absent.
Scanning is bounded to 50,000 documents and 64 folder levels; individual image
hash reads are limited to 256 MiB. Preview decoding snapshots at most 32 MiB in
app-private cache and attempts to delete that temporary copy after decoding.
Process-death leftovers are removed at the next process start when possible.
Preview decoding rejects images above 80 million pixels. The gallery queries at
most 60 indexed items at a time.
Stop requests are checked between documents and passed to cancellable SAF
queries/open calls and hash reads. Cancellation before a source's missing-entry
cleanup commits rolls back that transaction; cleanup already committed for an
earlier completed source is retained. A provider that ignores cancellation can
still delay an active read.

This is **not yet desktop feature parity**. No production ONNX weights or
validated real-checkpoint export is included. Results are model-package-specific
and cannot be assumed compatible with desktop
`ViT-B-32` / `laion2b_s34b_b79k`. Android supports OS-provided SAF
providers, which may expose remote storage if configured by the user, and a
native SMB2/3 LAN client. A real NAS/SMB server, credential, and provider
interoperability test has not been performed here. Guaranteed offline NAS
behavior and the desktop
`fotoatlas.shared-cache` format are not implemented. Shared-cache reuse remains
disabled unless a future implementation verifies exact checkpoint, preprocessing,
tokenizer, normalization, dimensions, datatype, and byte-order compatibility.
Private local photos, vectors, names, face data, and thumbnails are never written
to NAS/shared cache. EXIF capture-date filtering,
face features, and background/WorkManager scheduling are also absent. The
adaptive launcher, round, and monochrome icons reuse the existing Fotoatlas SVG
geometry. No model files are bundled or downloaded. Unsupported features are
not represented by placeholder results.

## Build and test

Requirements: JDK 17 and Android SDK Platform 35. The app supports Android 8.0
(API 26) and newer. From the repository root:

```bash
./gradlew :app:testDebugUnitTest :app:assembleDebug
python -m pytest tests/test_android_clip_export.py
```

The Python command requires the repository's development dependencies
(`python -m pip install -e '.[dev]'`).

The checked-in wrapper JAR matches the official Gradle 8.11.1 release
(`2db75c40782f5e8ba1fc278a5574bab070adccb2d21ca5a6e5ed840888448046`).
The wrapper verifies the distribution against the SHA-256 published by the
[Gradle version service](https://services.gradle.org/versions/all). CI checks
wrapper JAR provenance using Gradle's wrapper-validation action before running
the wrapper; Actions are pinned to full commit IDs. GitHub-hosted CI still
requires approval if the repository marks a pull request run `action_required`.

The test build is at `app/build/outputs/apk/debug/app-debug.apk`. Check its
observed byte size and digest with:

```bash
stat -c '%s' app/build/outputs/apk/debug/app-debug.apk
sha256sum app/build/outputs/apk/debug/app-debug.apk
aapt dump badging app/build/outputs/apk/debug/app-debug.apk | head -1
apksigner verify --verbose --print-certs app/build/outputs/apk/debug/app-debug.apk
```

The `aapt` output reports package name, `versionCode`, and `versionName`;
`apksigner` reports the signing certificate SHA-256. For an update, compare the
package name and certificate digest with the installed/prior APK and confirm the
new `versionCode` is greater. Record the observed APK size and SHA-256; do not
treat a locally generated debug signature as a stable release identity.
The debug APK is test-only and is signed with the local Gradle debug key; it is
not a release artifact. CI uploads the APK as a private, 14-day workflow
artifact only when the repository is private, with no signing secrets or public
release. This repository is public, so the workflow intentionally skips APK
artifact upload here rather than publish a public binary.

To install a locally built test APK on a test device with USB debugging enabled:

```bash
adb install app/build/outputs/apk/debug/app-debug.apk
```

Updates preserve app-private data when the package ID and signing key are the
same and the incoming `versionCode` is greater. Keep `applicationId` fixed and
increase `versionCode` monotonically for each update. A debug build from a
different machine may use a different debug key and fail to update an existing
install; uninstalling it removes app-private data. No permanent signing key is
created or configured here. A signed release requires the owner to provision a
private key and secure backup process; never put that key in the repository or
CI logs. No permanent key, signed release APK, or public binary is provided
here.

No emulator/device install, UI/TalkBack interaction, screen-size visual review,
real model quality/parity, update-preservation, real NAS, or real-photo test is
claimed unless separately run and recorded. The source-level JVM tests use
synthetic identifiers, vectors, and tokenizer fixtures only.
