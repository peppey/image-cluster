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
The model setup is currently unavailable in both application variants: no
independently trusted approval key is configured and real provisioning is
disabled. The prepared private-test setup selects three separate inputs via
the document picker: the ZIP model package, signed approval descriptor and
its binary signature. It never asks the user to provide the trust key or to
confirm a ZIP fingerprint as approval. It opens no document provider while
the gate is closed; when authorized in a future build, the provider may be
remote but the app does not fetch models itself. The signed transaction
stages the exact archive privately, validates the manifest and hashes, checks
the pinned authority, application identity and expiry, then validates and
probes both graphs before selecting a generation. Image vectors are normalized float32 values stored in the
app-private SQLite database, keyed by photo SHA-256 and the complete model
profile hash. Re-indexing fills missing vectors for unchanged catalog entries.
Text search runs the selected text encoder and ranks all matching stored
vectors (up to 10,000 candidates) by normalized cosine similarity before
displaying at most 60 results.
The full home view scrolls vertically, the gallery column count adapts to
available width, invalid years are reported, and the current filename/year
filters also constrain cluster candidates. The active model and embedding
coverage remain visible. Model import shows a spinner and can be cancelled
during the bounded descriptor/signature read, archive extraction, and validation; provider reads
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
SHA-256, which differ from the checkpoint SHA-256. These hashes are needed for
a separately issued signed approval; they cannot authorize Android import by
themselves. Existing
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

**Real checkpoint and device parity: NOT VERIFIED.** A versioned execution
contract now defines the runtime, preprocessing/tokenizer profiles,
dimensions, numerical gates, and ranking checks. A run-time fingerprint binds
that contract to the local checkpoint, Android bundle, and manifest; no
particular real checkpoint has been independently verified or approved by
this repository. A declared hash, provenance URL, or license expression is
not itself independent proof of model origin or licensing. The optional
harness below compares exact shared tensors/tokens separately from generated
image/text inputs processed by the production desktop and Android pipelines.
It has not been run with real weights or a device in this change, and makes no
production-parity claim.

An optional local harness is available in `tools/android_clip_parity.py`. It
does not download model weights, contact provenance URLs, access photo
collections, or upload results. It requires an operator-supplied local
checkpoint and Android package, their independently obtained SHA-256 values,
a provenance URL, and a reviewed license expression plus explicit
`--license-reviewed` acknowledgement. These attestations are checked against
the bytes and manifest, but remain operator-provided evidence, not proof of
licensing or model origin. Missing or inconsistent inputs produce a
`NOT VERIFIED` report. The canonical versioned execution contract and
deterministic generated RGB/alpha/grayscale/odd-size/EXIF/text fixtures can
be inspected locally:

```bash
python tools/android_clip_parity.py contract
python tools/android_clip_parity.py prepare --output parity-inputs.json
python -m pip install -e '.[android-parity]'
```

With an already available, independently verified checkpoint and its exported
Android bundle, generate the desktop PyTorch and desktop ONNX CPU evidence
(all inference is CPU-only, fp32, one thread):

```bash
python tools/android_clip_parity.py desktop-evidence \
  --checkpoint /local/path/to/verified.safetensors \
  --bundle /local/path/to/android-model.zip \
  --checkpoint-sha256 CHECKPOINT_SHA256 \
  --bundle-sha256 BUNDLE_SHA256 \
  --provenance-url https://reviewed-public-reference.example/model \
  --license-expression REVIEWED_LICENSE_EXPRESSION \
  --license-reviewed \
  --inputs parity-inputs.json \
  --output desktop-evidence.json
```

To capture actual Android-device output, build and install both local debug
test APKs on a user-selected test device. Copy only the generated fixture JSON
and the already verified model package into the app's private `files/parity`
directory:

```bash
./gradlew :app:assembleDebug :app:assembleDebugAndroidTest
adb install -r app/build/outputs/apk/debug/app-debug.apk
adb install -r app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk
adb shell run-as org.peppey.fotoatlas mkdir -p files/parity
adb push parity-inputs.json /data/local/tmp/fotoatlas-parity-inputs.json
adb push /local/path/to/android-model.zip /data/local/tmp/fotoatlas-parity-model.zip
adb shell run-as org.peppey.fotoatlas sh -c \
  'cat /data/local/tmp/fotoatlas-parity-inputs.json > files/parity/inputs.json'
adb shell run-as org.peppey.fotoatlas sh -c \
  'cat /data/local/tmp/fotoatlas-parity-model.zip > files/parity/bundle.zip'
adb shell am instrument -w \
  -e class org.peppey.fotoatlas.AndroidParityExportTest \
  -e checkpoint_sha256 CHECKPOINT_SHA256 \
  -e bundle_sha256 BUNDLE_SHA256 \
  -e provenance_url https://reviewed-public-reference.example/model \
  -e license_expression REVIEWED_LICENSE_EXPRESSION \
  -e license_reviewed true \
  -e execute_graphs true \
  org.peppey.fotoatlas.test/androidx.test.runner.AndroidJUnitRunner
adb exec-out run-as org.peppey.fotoatlas cat files/parity/android-evidence.json \
  > android-evidence.json
```

The instrumentation test writes only generated fixture tensors/tokens and
embeddings, never catalog or real-photo data. It uses the production sampled
BitmapFactory/EXIF loader, image resize/crop/normalization and BPE tokenizer,
and runs the imported ONNX graphs in the Android runtime. Select the intended
test device explicitly when more than one device is connected. All copied
model/evidence files remain local; remove them from the device after use.

Then compare the two local result files:

```bash
python tools/android_clip_parity.py compare \
  --checkpoint /local/path/to/verified.safetensors \
  --bundle /local/path/to/android-model.zip \
  --checkpoint-sha256 CHECKPOINT_SHA256 \
  --bundle-sha256 BUNDLE_SHA256 \
  --provenance-url https://reviewed-public-reference.example/model \
  --license-expression REVIEWED_LICENSE_EXPRESSION \
  --license-reviewed \
  --inputs parity-inputs.json \
  --desktop-evidence desktop-evidence.json \
  --android-evidence android-evidence.json \
  --output parity-report.json
```

The harness compares exact shared tensor/token inputs separately from
end-to-end production tensors and tokens. It records maximum/mean absolute
embedding error, cosine similarity, token mismatch locations, and top-k/mean
rank differences. Near-tie boundaries are reported as ambiguous rather than
treated as stable ranking agreement. Numerical gates are conservative
investigation thresholds, not validated guarantees. Desktop PyTorch,
desktop ONNX Runtime, and actual Android-device ONNX Runtime are labeled
separately; host ONNX success is not device evidence. A passing report means
only that the supplied local evidence met the declared gates. It is not a
general production-parity claim and does not enable shared-cache reuse.
No real checkpoint, Android device, or real photos were used to run this
harness in this change; until the owner runs the local steps above, real
checkpoint/device parity remains **NOT VERIFIED**.

The exported Android profile remains distinct from desktop OpenCLIP: Android's
text cleanup, image decoding/resampling, and preprocessing have not passed
embedding or ranking parity tests. The exporter has not yet been validated with
a real licensed checkpoint, and no weights are included or automatically
downloaded. Therefore it is an offline export tool, not a verified production
model delivery; no production semantic quality or parity is claimed.
A fingerprint alone establishes byte equality, not approval. The private-test
transaction requires the independently pinned authority's signature. ONNX
graphs are native-runtime inputs and this app does not yet enforce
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

## Private model provisioning boundary

Real model provisioning is disabled in the checked-in build. The Gradle
configuration exposes two separately named optional properties for a future
release-authority interface:

- `fotoatlas.private.bundleSource` identifies an external bundle source.
- `fotoatlas.private.releaseApproval` identifies a separate, read-only release
  approval descriptor.

When either property is supplied, the build currently fails closed; this PR
does not configure a release authority or activate real weights. The
application never reads a synthetic bundle as a real model, does not bundle
or download real weights, and does not enable shared-cache reuse. Synthetic
packages are test fixtures only.

An isolated, currently unused private-test approval verifier defines version 1
as exactly eleven ordered ASCII `key=value` lines ending in LF:
`version`, `purpose`, `application_id`, `model_id`, `profile`,
`checkpoint_sha256`, `source_url`, `manifest_sha256`, `archive_sha256`,
`not_before`, `expires`. Version is `fotoatlas.private-test-approval.v1`,
purpose is `private-test`, timestamps are canonical Unix seconds, and expiry
is exclusive. Validity is limited to 366 days and dates from 2025 through
2099. The signature is raw RSA PKCS#1 v1.5 with SHA-256 over the exact bytes;
the separately supplied trusted public key is DER SubjectPublicKeyInfo (RSA
2048–4096 bits), never a key taken from the payload or package. Both hashes
are calculated independently from the actual manifest and archive by the
signed-generation transaction and reload. Build-time provisioning and actual
model activation remain disabled. No authority is configured; any future
provisioning must independently anchor the public key. Offline device time
is not a production trust guarantee.

The `privateDebug` build type is a separately installable **Fotoatlas Test**
app (`org.peppey.fotoatlas.privatetest`). Android gives it a separate private
app-data sandbox; it does not migrate or access the regular app's data or
persisted grants. Its permissions and model restrictions are unchanged. It is
a debuggable test build, not a release or approval for real models. The
regular app remains `org.peppey.fotoatlas`.

The `PrivateTestApprovalStore` prepares a bounded signed archive, its
separately supplied descriptor/signature and extracted model files together
in one private staging generation. It checks the signature, exact manifest
bytes, package identity and declared artifact hashes before the shared
importer's graph-validation boundary. Only after validation and rechecking
the retained bytes and time does it atomically replace the single generation
pointer; a failed replacement retains the previous generation. It also
persists the greatest observed device time in app-private storage and rejects
an absent, malformed, or lower subsequent time. This is best-effort rollback
detection, not tamper-proof time: a rooted device or restored private-data
backup can roll back the record. The app's status, semantic search,
clustering and indexing now select only this signed generation. The app checks
its actual application identity and the existing disabled provisioning flag;
no independently trusted key is configured. Both app variants remain
fail-closed, and the old unsigned model pointer is not a fallback. The
previous unsigned import confirmation has been removed. The prepared UI and
reload share the same application gate; the UI explains the disabled state
and opens no provider without an independently provisioned trust anchor and
a separately authorized build flag. Key provisioning and actual activation
remain future work. Transaction, setup-input and reload tests use synthetic
archive bytes, ephemeral test keys and a stub graph boundary.

Model archive snapshots and import staging check the destination filesystem's
reported usable bytes before creating files and before each bounded write.
They reserve 16 MiB for unrelated app/system activity, check the actual archive
and measured expanded bytes, and recheck remaining expansion space while
extracting. Import temporarily needs free space for the actual expanded
archive contents plus that reserve; the archive itself is already consuming
space in the same private filesystem. The existing archive and entry limits
remain independent. I/O or capacity failure aborts staging and preserves the
previous signed generation pointer and previously installed models.

The signed generation retains the source archive and extracted model together.
Reload revalidates the signed archive, descriptor, recorded time, exact manifest
and installed artifact hashes before the graph probe and again before model
use. It does not trust a previously accepted descriptor alone. A re-import or recovery flow must
account for the archive and a complete extracted staging copy coexisting, plus
the safety reserve. The legacy model importer does not retain the archive.
No current real-model activation gate has changed.

The normal app keeps the gallery usable and shows an optional model setup
action. When no approved real package is available, setup is reported as
unavailable. The advanced document-provider import remains available, but it
must match the fixed OpenCLIP ViT-B-32/laion2b_s34b_b79k identity and existing
profile contract before activation. Synthetic manifests, changed package
bytes, missing approvals, identity mismatches, cancellation, storage limits,
and interrupted setup must leave the active model and gallery catalog
unchanged.

A future bundled APK asset would be extractable by anyone holding the APK; an
APK must not be presented as private model distribution. Provenance, deployment
rights, license/export approval, real bundle digest, graph-to-checkpoint
parity, and real-device/airplane-mode acceptance remain separate unresolved
gates.

## Build and test

Requirements: JDK 17 and Android SDK Platform 35. The app supports Android 8.0
(API 26) and newer. From the repository root:

```bash
./gradlew :app:testDebugUnitTest :app:assembleDebug :app:assembleDebugAndroidTest
./gradlew :app:testPrivateDebugUnitTest :app:assemblePrivateDebug
python -m pytest tests/test_android_clip_export.py tests/test_android_clip_parity.py
```

The existing instrumentation test target is the regular debug build. The
identity instrumentation check requires a device or emulator and can be run
separately with
`./gradlew :app:connectedDebugAndroidTest -Pandroid.testInstrumentationRunnerArguments.class=org.peppey.fotoatlas.BuildIdentityInstrumentedTest`.
Building either variant or running its JVM tests does not establish on-device
installation, sandbox isolation, or UI behavior.

For the `privateDebug` addition, local verification stopped before compilation
because Android Gradle Plugin 8.9.2 could not be resolved. Neither variant's
build or tests nor the new instrumentation check were run in that environment;
the new variant still needs build and device/emulator verification.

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
