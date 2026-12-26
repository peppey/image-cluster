# Android

The `app/` module is a standalone native Kotlin app. It does not use the desktop
HTTP server or a WebView, requests no broad storage permission, and declares no
Internet permission. Android's document picker grants read access only to the
files/folders the user selects. The app stores its index in its private SQLite
database and never modifies selected originals. Source identifiers are stable
hashes of their persisted document URI; URI values and file names are not written
to application logs.

The app itself has no network permission or remote service. A selected Android
document provider may represent remote storage and may need connectivity; that
provider behavior is outside the current offline/NAS support contract.

## Current scope

This first Android slice supports selecting individual images or a folder tree,
read-only incremental indexing with bounded SHA-256 reads, cancellation, local
filename filtering, a modified-year filter, and a thumbnail/detail grid. When a
provider supplies size and modification time, unchanged items are skipped;
otherwise the app hashes the content. Index updates are committed per image so
interruption preserves completed work.
After a complete, error-free source scan, entries no longer present in that
source are removed from the local catalog. Cancellation, traversal limits,
permission loss, and provider or file errors preserve existing entries.
The Android database is independent of the desktop database.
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

This is **not yet desktop feature parity**. It does not currently provide
ViT-B/32 ONNX image or text embeddings, semantic search, cluster landscapes,
EXIF capture-date filtering, NAS/SMB or shared-cache access, face features,
background/WorkManager scheduling. The adaptive launcher, round, and monochrome
icons reuse the existing Fotoatlas SVG geometry. No model files are bundled or
downloaded. These features are not represented by placeholder results. The optional desktop CLIP model and
`fotoatlas.shared-cache` are not assumed compatible with Android.

## Build and test

Requirements: JDK 17 and Android SDK Platform 35. The app supports Android 8.0
(API 26) and newer. From the repository root:

```bash
./gradlew :app:testDebugUnitTest :app:assembleDebug
```

The checked-in wrapper JAR matches the official Gradle 8.11.1 release
(`2db75c40782f5e8ba1fc278a5574bab070adccb2d21ca5a6e5ed840888448046`).
The wrapper verifies the distribution against the SHA-256 published by the
[Gradle version service](https://services.gradle.org/versions/all). CI checks
wrapper JAR provenance using Gradle's wrapper-validation action before running
the wrapper; Actions are pinned to full commit IDs. GitHub-hosted CI still
requires approval if the repository marks a pull request run `action_required`.

The test build is at `app/build/outputs/apk/debug/app-debug.apk`. Check its
observed size with `stat -c '%s' app/build/outputs/apk/debug/app-debug.apk` and
its signature with `apksigner verify --print-certs app/build/outputs/apk/debug/app-debug.apk`.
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
CI logs.

No emulator/device install, update-preservation, real NAS or real-photo test is
claimed unless separately run and recorded. The source-level JVM tests use
synthetic identifiers and byte arrays only.
