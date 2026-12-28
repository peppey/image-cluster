package org.peppey.fotoatlas

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.security.KeyPair
import java.security.KeyPairGenerator
import java.security.MessageDigest
import java.security.Signature
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

class PrivateTestApprovalStoreTest {
    private val authority = KeyPairGenerator.getInstance("RSA").apply {
        initialize(2048)
    }.generateKeyPair()
    private var now = 1767225600L

    @Test
    fun persistsAndRevalidatesSignedArchiveBeforeCallbackAcrossStoreInstances() {
        val directory = newTempDirectory()
        try {
            val bundle = syntheticBundle()
            val signed = signedApproval(bundle)
            StandardOpenClipIdentity.requireApproved(ModelManifest.parse(manifestBytes()))
            val store = store(directory)
            assertTrue(store.install(ByteArrayInputStream(bundle), signed.first, signed.second))
            var callbacks = 0
            val archive = store(directory).useVerifiedArchive { file ->
                callbacks++
                file.readBytes()
            }
            assertNotNull(archive)
            assertTrue(archive!!.contentEquals(bundle))
            assertEquals(1, callbacks)

            now++
            assertTrue(store(directory).useVerifiedArchive { true } == true)
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun rejectsMissingAnchorWrongApplicationAndTamperingBeforeCallback() {
        val directory = newTempDirectory()
        try {
            val bundle = syntheticBundle()
            val signed = signedApproval(bundle)
            assertFalse(store(directory, key = null).install(ByteArrayInputStream(bundle), signed.first, signed.second))
            assertFalse(store(directory, appId = "org.peppey.fotoatlas").install(
                ByteArrayInputStream(bundle), signed.first, signed.second,
            ))
            val store = store(directory)
            assertTrue(store.install(ByteArrayInputStream(bundle), signed.first, signed.second))
            val archive = File(activeDirectory(directory), "model.zip")
            archive.writeText("tampered archive")
            var graphCalls = 0
            assertNull(store.useVerifiedArchive { graphCalls++; true })
            assertEquals(0, graphCalls)
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun rejectsChangedDescriptorSignatureAndArchiveWithoutCallingGraphBoundary() {
        listOf("approval.payload", "approval.signature", "model.zip").forEach { filename ->
            val directory = newTempDirectory()
            try {
                val bundle = syntheticBundle()
                val signed = signedApproval(bundle)
                val store = store(directory)
                assertTrue(store.install(ByteArrayInputStream(bundle), signed.first, signed.second))
                val file = File(activeDirectory(directory), filename)
                val original = file.readBytes()
                file.writeBytes(original + byteArrayOf(1))
                var graphCalls = 0
                assertNull(store.useVerifiedArchive { graphCalls++; true })
                assertEquals(filename, 0, graphCalls)
            } finally {
                directory.deleteRecursively()
            }
        }
    }

    @Test
    fun rejectsArchiveWithArtifactBytesThatDoNotMatchSignedManifest() {
        val directory = newTempDirectory()
        try {
            val archive = syntheticBundle()
            val alteredArchive = alterImageBytesWithoutChangingManifest(archive)
            val signed = signedApproval(alteredArchive)
            val store = store(directory)
            assertFalse(store.install(ByteArrayInputStream(alteredArchive), signed.first, signed.second))
            assertFalse(File(directory, "active-approval").exists())
            var graphCalls = 0
            assertNull(store.useVerifiedArchive { graphCalls++; true })
            assertEquals(0, graphCalls)
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun rejectsSignedManifestsThatViolateSharedIdentityOrPreviousPrecisionBounds() {
        val changes = listOf(
            "profile" to "fotoatlas.invalid.v1",
            "image_preprocessing" to "invalid",
            "checkpoint_sha256" to "a".repeat(64),
            "input_size" to 32,
            "mean" to org.json.JSONArray(listOf(0.4814546715, 0.4578275, 0.40821073)),
        )
        changes.forEach { (field, value) ->
            val directory = newTempDirectory()
            try {
                val changedManifest = JSONObject(manifestBytes().toString(Charsets.UTF_8))
                    .put(field, value).toString().toByteArray(Charsets.UTF_8)
                val bundle = syntheticBundle(changedManifest)
                val signed = signedApproval(bundle, manifestBytes = changedManifest)
                val store = store(directory)
                assertFalse(field, store.install(ByteArrayInputStream(bundle), signed.first, signed.second))
                assertNull(store.useVerifiedArchive { error("Unexpected graph validation") })
                assertFalse(File(directory, "active-approval").exists())
            } finally {
                directory.deleteRecursively()
            }
        }
    }

    @Test
    fun rejectsExpiredApprovalAndPersistedClockRollbackBeforeCallback() {
        val expiredDirectory = newTempDirectory()
        try {
            val bundle = syntheticBundle()
            val signed = signedApproval(bundle, expires = 1767225610L)
            val store = store(expiredDirectory)
            assertTrue(store.install(ByteArrayInputStream(bundle), signed.first, signed.second))
            now = 1767225610L
            var graphCalls = 0
            assertNull(store.useVerifiedArchive { graphCalls++; true })
            assertEquals(0, graphCalls)
        } finally {
            expiredDirectory.deleteRecursively()
        }

        now = 1767225600L
        val rollbackDirectory = newTempDirectory()
        try {
            val bundle = syntheticBundle()
            val signed = signedApproval(bundle)
            assertTrue(store(rollbackDirectory).install(
                ByteArrayInputStream(bundle), signed.first, signed.second,
            ))
            now += 20
            assertTrue(store(rollbackDirectory).useVerifiedArchive { true } == true)
            now -= 1
            var graphCalls = 0
            assertNull(store(rollbackDirectory).useVerifiedArchive { graphCalls++; true })
            assertEquals(0, graphCalls)
        } finally {
            rollbackDirectory.deleteRecursively()
            now = 1767225600L
        }
    }

    @Test
    fun rejectedReplacementLeavesPreviousVerifiedArchiveIntact() {
        val directory = newTempDirectory()
        try {
            val bundle = syntheticBundle()
            val signed = signedApproval(bundle)
            val store = store(directory)
            assertTrue(store.install(ByteArrayInputStream(bundle), signed.first, signed.second))
            assertFalse(store.install(ByteArrayInputStream(bundle), signed.first, byteArrayOf(1)))
            assertTrue(store.useVerifiedArchive { it.isFile } == true)
        } finally {
            directory.deleteRecursively()
        }
    }

    private fun store(directory: File, key: ByteArray? = authority.public.encoded, appId: String = PRIVATE_APP_ID) =
        PrivateTestApprovalStore(
            directory,
            key,
            appId,
            nowEpochSeconds = { now },
        )

    private fun signedApproval(
        bundle: ByteArray,
        expires: Long = 1767225700L,
        manifestBytes: ByteArray = manifestBytes(),
    ): Pair<ByteArray, ByteArray> {
        val payload = listOf(
            "version=fotoatlas.private-test-approval.v1",
            "purpose=private-test",
            "application_id=$PRIVATE_APP_ID",
            "model_id=open_clip:ViT-B-32:laion2b_s34b_b79k",
            "profile=fotoatlas.android-onnx.v1",
            "checkpoint_sha256=ac4f8c4b88af6d963118cbf40ad93176d092abbedfcb752601ae1866352656e6",
            "source_url=https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
            "manifest_sha256=${sha256(manifestBytes)}",
            "archive_sha256=${sha256(bundle)}",
            "not_before=1767225500",
            "expires=$expires",
        ).joinToString("\n", postfix = "\n").toByteArray(Charsets.US_ASCII)
        val signature = Signature.getInstance("SHA256withRSA").run {
            initSign(authority.private)
            update(payload)
            sign()
        }
        return payload to signature
    }

    private fun syntheticBundle(manifest: ByteArray = manifestBytes()): ByteArray {
        val artifacts = linkedMapOf(
            "image.onnx" to byteArrayOf(1, 2, 3),
            "text.onnx" to byteArrayOf(4, 5, 6),
            "vocab.json" to "{}".toByteArray(),
            "merges.txt" to "# synthetic fixture\n".toByteArray(),
        )
        return ByteArrayOutputStream().use { bytes ->
            ZipOutputStream(bytes).use { zip ->
                (artifacts + ("manifest.json" to manifest)).forEach { (name, content) ->
                    zip.putNextEntry(ZipEntry(name))
                    zip.write(content)
                    zip.closeEntry()
                }
            }
            bytes.toByteArray()
        }
    }

    private fun alterImageBytesWithoutChangingManifest(archive: ByteArray): ByteArray {
        val contents = linkedMapOf<String, ByteArray>()
        java.util.zip.ZipInputStream(ByteArrayInputStream(archive)).use { zip ->
            while (true) {
                val entry = zip.nextEntry ?: break
                contents[entry.name] = zip.readBytes()
            }
        }
        contents["image.onnx"] = byteArrayOf(9, 9, 9)
        return ByteArrayOutputStream().use { bytes ->
            ZipOutputStream(bytes).use { zip ->
                contents.forEach { (name, content) ->
                    zip.putNextEntry(ZipEntry(name))
                    zip.write(content)
                    zip.closeEntry()
                }
            }
            bytes.toByteArray()
        }
    }

    private fun manifestBytes(
        artifacts: Map<String, ByteArray> = linkedMapOf(
            "image.onnx" to byteArrayOf(1, 2, 3),
            "text.onnx" to byteArrayOf(4, 5, 6),
            "vocab.json" to "{}".toByteArray(),
            "merges.txt" to "# synthetic fixture\n".toByteArray(),
        ),
    ): ByteArray {
        val digests = JSONObject()
        artifacts.forEach { (name, content) -> digests.put(name, sha256(content)) }
        return JSONObject()
            .put("profile", "fotoatlas.android-onnx.v1")
            .put("model_id", "open_clip:ViT-B-32:laion2b_s34b_b79k")
            .put("checkpoint_sha256", "ac4f8c4b88af6d963118cbf40ad93176d092abbedfcb752601ae1866352656e6")
            .put("source_url", "https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K")
            .put("image_preprocessing", "rgb-white-short-edge-bilinear-center-crop-mean-std-v1")
            .put("image_loader_profile", "android-bitmapfactory-sampled-exif-transpose-v1")
            .put("tokenizer_profile", "fotoatlas.byte-bpe-lowercase-whitespace-v1")
            .put("text_normalization", "unicode-lowercase-whitespace-delimited-v1")
            .put("name", "synthetic approval fixture")
            .put("version", "test-1")
            .put("license_expression", "LicenseRef-Test")
            .put("exporter", "fotoatlas-android-export/1.0.0")
            .put("open_clip_version", "2.24.0")
            .put("torch_version", "2.10.0")
            .put("onnx_version", "1.21.0")
            .put("opset", 17)
            .put("embedding_dimensions", 512)
            .put("image_input", "pixels")
            .put("image_output", "image_embedding")
            .put("image_shape", org.json.JSONArray(listOf(1, 3, 224, 224)))
            .put("text_input", "tokens")
            .put("text_output", "text_embedding")
            .put("text_shape", org.json.JSONArray(listOf(1, 77)))
            .put("start_token", 49406)
            .put("end_token", 49407)
            .put("pad_token", 0)
            .put("input_size", 224)
            .put("context_length", 77)
            .put("mean", org.json.JSONArray(listOf(0.48145466, 0.4578275, 0.40821073)))
            .put("std", org.json.JSONArray(listOf(0.26862954, 0.26130258, 0.27577711)))
            .put("sha256", digests)
            .toString()
            .toByteArray(Charsets.UTF_8)
    }

    private fun sha256(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes)
            .joinToString("") { "%02x".format(it.toInt() and 0xff) }

    private fun newTempDirectory(): File =
        File(System.getProperty("java.io.tmpdir"), "fotoatlas-approval-${System.nanoTime()}")
            .apply { check(mkdir()) }

    private fun activeDirectory(directory: File): File =
        File(directory, File(directory, "active-approval").readText().trim())

    companion object {
        private const val PRIVATE_APP_ID = "org.peppey.fotoatlas.privatetest"
    }
}
