package org.peppey.fotoatlas

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.security.MessageDigest
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

class ModelBundleTest {
    @Test
    fun standardIdentityAcceptsOnlyExactOfficialProvenanceAndPinnedCheckpoint() {
        val directory = newTempDirectory()
        try {
            val preview = ModelBundleImporter(directory).inspect(ByteArrayInputStream(bundle()))
            try {
                val metadata = preview.manifest.copy(
                    checkpointSha256 = StandardOpenClipIdentity.CHECKPOINT_SHA256,
                    sourceUrl = "https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
                    embeddingDimensions = 512,
                    imageShape = longArrayOf(1, 3, 224, 224),
                    textShape = longArrayOf(1, 77),
                    contextLength = 77,
                    inputSize = 224,
                    startToken = 49406L,
                    endToken = 49407L,
                    padToken = 0L,
                    mean = floatArrayOf(0.48145466f, 0.4578275f, 0.40821073f),
                    std = floatArrayOf(0.26862954f, 0.26130258f, 0.27577711f),
                )
                val checkpointUrl =
                    "https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K/blob/main/open_clip_model.safetensors"
                listOf(metadata.sourceUrl, checkpointUrl).forEach { url ->
                    StandardOpenClipIdentity.requireApproved(metadata.copy(sourceUrl = url))
                    assertTrue(runCatching {
                        StandardOpenClipIdentity.requireApproved(
                            metadata.copy(sourceUrl = url, checkpointSha256 = "0".repeat(64)),
                        )
                    }.isFailure)
                }
                listOf(
                    "https://example.invalid/checkpoint",
                    metadata.sourceUrl + "/",
                    checkpointUrl + "?download=true",
                    checkpointUrl.replace("/blob/", "/resolve/"),
                ).forEach { url ->
                    assertTrue(runCatching {
                        StandardOpenClipIdentity.requireApproved(metadata.copy(sourceUrl = url))
                    }.isFailure)
                }
                assertTrue(runCatching {
                    StandardOpenClipIdentity.requireApproved(metadata.copy(embeddingDimensions = 3))
                }.isFailure)
            } finally {
                preview.close()
            }
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun syntheticFixtureIsRejectedByFixedRealModelIdentity() {
        val archive = bundle()
        val directory = newTempDirectory()
        val preview = ModelBundleImporter(directory).inspect(
            ByteArrayInputStream(archive),
        )
        try {
            assertTrue(runCatching {
                StandardOpenClipIdentity.requireApproved(preview.manifest)
            }.isFailure)
        } finally {
            preview.close()
            directory.deleteRecursively()
        }
    }

    @Test
    fun importsTrustedSyntheticOnnxBundleAndRunsImageAndTextInference() {
        val modelDirectory = newTempDirectory()
        try {
            val archive = bundle()
            val expectedHash = sha256(archive)
            val importer = ModelBundleImporter(modelDirectory)
            val preview = importer.inspect(ByteArrayInputStream(archive))
            assertEquals(archive.size.toLong(), preview.archiveBytes)
            assertEquals(expectedHash, preview.archiveSha256)
            assertEquals("synthetic plumbing fixture", preview.manifest.name)
            assertTrue(preview.manifest.sourceUrl.endsWith("/checkpoint"))
            val imported = importer.import(preview, expectedHash, allowSyntheticTestProfiles = true)
            assertTrue(!preview.archive.exists())

            assertTrue(File(modelDirectory, "active-model").isFile)
            assertEquals(imported.manifest.profileHash, File(modelDirectory, "active-model").readText())
            val active = ModelBundleImporter(modelDirectory).loadActiveModel(
                allowSyntheticTestProfiles = true,
            )!!
            val reimported = ModelBundleImporter(modelDirectory).import(
                ByteArrayInputStream(archive),
                expectedHash,
                allowSyntheticTestProfiles = true,
            )
            assertEquals(active.manifest.profileHash, reimported.manifest.profileHash)
            OnnxClipEncoder(active).use { encoder ->
                val fixture = JSONObject(
                    requireNotNull(javaClass.getResourceAsStream("/android_clip_profile_v1.json"))
                        .bufferedReader().use { it.readText() },
                ).getJSONObject("synthetic_onnx_plumbing")
                val tokens = fixture.getJSONArray("tokens").let { values ->
                    LongArray(values.length()) { values.getLong(it) }
                }
                val images = fixture.getJSONArray("images")
                fun imageTensor(index: Int): FloatArray {
                    val channels = images.getJSONObject(index).getJSONArray("channels")
                    return FloatArray(3 * 32 * 32) { position ->
                        channels.getDouble(position / (32 * 32)).toFloat()
                    }
                }
                val textVector = encoder.encodeText("a")
                assertArrayClose(fixture.getJSONArray("text_embedding"), encoder.encodeTextTokens(tokens))
                assertArrayClose(fixture.getJSONArray("text_embedding"), textVector)
                assertTrue(runCatching { encoder.encodeTextTokens(tokens.dropLast(1).toLongArray()) }.isFailure)
                val imageVector = encoder.encodeImageTensor(imageTensor(0))
                assertArrayClose(images.getJSONObject(0).getJSONArray("embedding"), imageVector)
                assertEquals(3, textVector.size)
                assertEquals(3, imageVector.size)
                assertTrue(textVector.all(Float::isFinite))
                assertTrue(imageVector.all(Float::isFinite))
                assertTrue(kotlin.math.abs(imageVector.sumOf { it.toDouble() * it } - 1.0) < 0.00001)
                val secondImage = encoder.encodeImageTensor(imageTensor(1))
                assertArrayClose(images.getJSONObject(1).getJSONArray("embedding"), secondImage)
                assertTrue(runCatching { encoder.encodeImageTensor(FloatArray(1)) }.isFailure)
                val ranked = VectorMath.search(
                    textVector,
                    listOf(PhotoVector("photo-a", imageVector), PhotoVector("photo-b", secondImage)),
                    setOf("photo-a", "photo-b"),
                    limit = 2,
                )
                assertEquals(
                    (0 until fixture.getJSONArray("expected_ids").length())
                        .map { fixture.getJSONArray("expected_ids").getString(it) },
                    ranked.map { it.id },
                )
                assertTrue(ranked.first().score > ranked.last().score)
            }
        } finally {
            modelDirectory.deleteRecursively()
        }
    }

    @Test
    fun rejectsWrongIndependentFingerprintWithoutReplacingActiveModel() {
        val modelDirectory = newTempDirectory()
        try {
            val archive = bundle()
            val active = ModelBundleImporter(modelDirectory).import(
                ByteArrayInputStream(archive),
                sha256(archive),
                allowSyntheticTestProfiles = true,
            )
            val activePointer = File(modelDirectory, "active-model").readText()
            val preview = ModelBundleImporter(modelDirectory).inspect(ByteArrayInputStream(archive))
            val result = runCatching {
                ModelBundleImporter(modelDirectory).import(preview, "0".repeat(64))
            }

            assertTrue(result.isFailure)
            assertEquals(active.manifest.profileHash, activePointer)
            assertEquals(activePointer, File(modelDirectory, "active-model").readText())
            assertTrue(File(modelDirectory, activePointer).isDirectory)
            assertTrue(!preview.archive.exists())
        } finally {
            modelDirectory.deleteRecursively()
        }
    }

    @Test
    fun cancellationBeforeImportLeavesNoStagingOrActiveModel() {
        val modelDirectory = newTempDirectory()
        try {
            val archive = bundle()
            val result = runCatching {
                ModelBundleImporter(modelDirectory).import(
                    ByteArrayInputStream(archive), sha256(archive), isCancelled = { true },
                )
            }

            assertTrue(result.isFailure)
            assertTrue(modelDirectory.listFiles().orEmpty().isEmpty())
        } finally {
            modelDirectory.deleteRecursively()
        }
    }

    @Test
    fun cancellationDuringPreviewRemovesThePrivateSnapshot() {
        val modelDirectory = newTempDirectory()
        try {
            val result = runCatching {
                ModelBundleImporter(modelDirectory).inspect(ByteArrayInputStream(bundle())) { true }
            }

            assertTrue(result.isFailure)
            assertTrue(modelDirectory.listFiles().orEmpty().isEmpty())
        } finally {
            modelDirectory.deleteRecursively()
        }
    }

    @Test
    fun insufficientStorageBeforePreviewCreatesNoSnapshot() {
        val modelDirectory = newTempDirectory()
        try {
            val result = runCatching {
                ModelBundleImporter(modelDirectory) { 0L }
                    .inspect(ByteArrayInputStream(bundle()))
            }
            assertTrue(result.isFailure)
            assertTrue(result.exceptionOrNull()?.message?.contains("Not enough private storage") == true)
            assertTrue(modelDirectory.listFiles().orEmpty().isEmpty())
        } finally {
            modelDirectory.deleteRecursively()
        }
    }

    @Test
    fun storageExhaustionDuringPreviewRemovesPartialSnapshot() {
        val modelDirectory = newTempDirectory()
        try {
            val archive = bundle()
            var checks = 0
            val input = object : ByteArrayInputStream(archive) {
                override fun read(buffer: ByteArray, offset: Int, length: Int): Int =
                    super.read(buffer, offset, minOf(length, 64))
            }
            val result = runCatching {
                ModelBundleImporter(modelDirectory) {
                    checks++
                    if (checks >= 4) 0L else Long.MAX_VALUE
                }.inspect(input)
            }
            assertTrue(result.isFailure)
            assertTrue(result.exceptionOrNull()?.message?.contains("Not enough private storage") == true)
            assertTrue(modelDirectory.listFiles().orEmpty().isEmpty())
        } finally {
            modelDirectory.deleteRecursively()
        }
    }

    @Test
    fun storageExhaustionBeforeAndDuringExtractionPreservesActiveModelAndCleansStaging() {
        listOf(2, 4).forEach { failOnCheck ->
            val modelDirectory = newTempDirectory()
            try {
                val activeModelId = "d".repeat(64)
                File(modelDirectory, activeModelId).mkdir()
                File(modelDirectory, "active-model").writeText(activeModelId)
                val preview = ModelBundleImporter(modelDirectory)
                    .inspect(ByteArrayInputStream(bundle()))
                var checks = 0
                val result = runCatching {
                    ModelBundleImporter(modelDirectory) {
                        checks++
                        if (checks >= failOnCheck) 0L else Long.MAX_VALUE
                    }.import(preview, preview.archiveSha256, allowSyntheticTestProfiles = true)
                }
                assertTrue(result.isFailure)
                assertTrue(result.exceptionOrNull()?.message?.contains("Not enough private storage") == true)
                assertEquals(activeModelId, File(modelDirectory, "active-model").readText())
                assertTrue(File(modelDirectory, activeModelId).isDirectory)
                assertTrue(modelDirectory.listFiles().orEmpty().none {
                    it.name.startsWith(".import-") || it.name.startsWith(".preview-")
                })
            } finally {
                modelDirectory.deleteRecursively()
            }
        }
    }

    @Test
    fun storageExhaustionDuringDirectImportRemovesArchiveAndPreservesActiveModel() {
        val modelDirectory = newTempDirectory()
        try {
            val activeModelId = "e".repeat(64)
            File(modelDirectory, activeModelId).mkdir()
            File(modelDirectory, "active-model").writeText(activeModelId)
            val archive = bundle()
            val input = object : ByteArrayInputStream(archive) {
                override fun read(buffer: ByteArray, offset: Int, length: Int): Int =
                    super.read(buffer, offset, minOf(length, 64))
            }
            var checks = 0
            val result = runCatching {
                ModelBundleImporter(modelDirectory) {
                    checks++
                    if (checks >= 4) 0L else Long.MAX_VALUE
                }.import(input, sha256(archive), allowSyntheticTestProfiles = true)
            }
            assertTrue(result.isFailure)
            assertTrue(result.exceptionOrNull()?.message?.contains("Not enough private storage") == true)
            assertEquals(activeModelId, File(modelDirectory, "active-model").readText())
            assertTrue(File(modelDirectory, activeModelId).isDirectory)
            assertTrue(modelDirectory.listFiles().orEmpty().none { it.name.startsWith(".import-") })
        } finally {
            modelDirectory.deleteRecursively()
        }
    }

    private fun bundle(): ByteArray {
        val artifacts = linkedMapOf(
            "image.onnx" to SYNTHETIC_IMAGE_MODEL.decodeBase64(),
            "text.onnx" to TEXT_MODEL.decodeBase64(),
            "vocab.json" to """{"a</w>":7}""".toByteArray(),
            "merges.txt" to "#version: 0.2\n".toByteArray(),
        )
        val digests = JSONObject()
        artifacts.forEach { (name, bytes) -> digests.put(name, sha256(bytes)) }
        val manifest = JSONObject()
            .put("profile", "fotoatlas.android-onnx.v1")
            .put("model_id", "open_clip:ViT-B-32:laion2b_s34b_b79k")
            .put("image_preprocessing", "rgb-white-short-edge-bilinear-center-crop-mean-std-v1")
            .put("image_loader_profile", "android-bitmapfactory-sampled-exif-transpose-v1")
            .put("tokenizer_profile", "fotoatlas.byte-bpe-lowercase-whitespace-v1")
            .put("text_normalization", "unicode-lowercase-whitespace-delimited-v1")
            .put("name", "synthetic plumbing fixture")
            .put("version", "test-1")
            .put("checkpoint_sha256", "a".repeat(64))
            .put("source_url", "https://example.invalid/checkpoint")
            .put("license_expression", "LicenseRef-Test")
            .put("exporter", "fotoatlas-android-export/1.0.0")
            .put("open_clip_version", "2.24.0")
            .put("torch_version", "2.10.0")
            .put("onnx_version", "1.21.0")
            .put("opset", 17)
            .put("embedding_dimensions", 3)
            .put("image_input", "pixels")
            .put("image_output", "image_embedding")
            .put("image_shape", JSONArray(listOf(1, 3, 32, 32)))
            .put("text_input", "tokens")
            .put("text_output", "text_embedding")
            .put("text_shape", JSONArray(listOf(1, 8)))
            .put("context_length", 8)
            .put("start_token", 1)
            .put("end_token", 2)
            .put("pad_token", 0)
            .put("input_size", 32)
            .put("mean", JSONArray(listOf(0.5, 0.5, 0.5)))
            .put("std", JSONArray(listOf(0.5, 0.5, 0.5)))
            .put("sha256", digests)
        artifacts["manifest.json"] = manifest.toString().toByteArray()
        return ByteArrayOutputStream().use { bytes ->
            ZipOutputStream(bytes).use { zip ->
                artifacts.forEach { (name, contents) ->
                    zip.putNextEntry(ZipEntry(name))
                    zip.write(contents)
                    zip.closeEntry()
                }
            }
            bytes.toByteArray()
        }
    }

    private fun sha256(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes)
            .joinToString("") { "%02x".format(it.toInt() and 0xff) }

    private fun assertArrayClose(expected: JSONArray, actual: FloatArray) {
        assertEquals(expected.length(), actual.size)
        val reference = DoubleArray(expected.length()) { expected.getDouble(it) }
        val maxError = actual.indices.maxOf { kotlin.math.abs(actual[it] - reference[it]) }
        val dot = actual.indices.sumOf { actual[it] * reference[it] }
        val actualNorm = kotlin.math.sqrt(actual.sumOf { it.toDouble() * it })
        val referenceNorm = kotlin.math.sqrt(reference.sumOf { it * it })
        assertTrue(maxError <= 0.00001)
        assertTrue(dot / (actualNorm * referenceNorm) >= 0.99999)
    }

    private fun newTempDirectory(): File =
        File(System.getProperty("java.io.tmpdir"), "fotoatlas-model-${System.nanoTime()}")
            .apply { check(mkdir()) }

    private fun String.decodeBase64(): ByteArray =
        java.util.Base64.getDecoder().decode(this)

    companion object {
        private const val TEXT_MODEL =
            "CAkSDmZvdG9hdGxhcy10ZXN0Ou4BCjQKBnRva2VucwoGc3RhcnRzCgRlbmRzCgRheGVzCgVzdGVwcxIIc2VsZWN0ZWQiBVNsaWNlCisKCHNlbGVjdGVkEg50ZXh0X2VtYmVkZGluZyIEQ2FzdCoJCgJ0bxgBoAECEg5zeW50aGV0aWMtdGV4dCoPCAEQBzoBAEIGc3RhcnRzKg0IARAHOgEDQgRlbmRzKg0IARAHOgEBQgRheGVzKg4IARAHOgEBQgVzdGVwc1oYCgZ0b2tlbnMSDgoMCAcSCAoCCAEKAggIYiAKDnRleHRfZW1iZWRkaW5nEg4KDAgBEggKAggBCgIIA0IECgAQDQ=="
    }
}
