package org.peppey.fotoatlas

import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.concurrent.CancellationException
import java.util.zip.ZipInputStream

internal class PrivateTestApprovalStore(
    private val directory: File,
    trustedPublicKeySpki: ByteArray?,
    private val applicationId: String,
    private val nowEpochSeconds: () -> Long?,
    private val usableSpaceBytes: (File) -> Long = { it.usableSpace },
) {
    private val trustedKey = trustedPublicKeySpki?.copyOf()

    @Synchronized
    fun install(
        archive: InputStream,
        payload: ByteArray?,
        signature: ByteArray?,
        isCancelled: () -> Boolean = { false },
    ): Boolean = archive.use { source ->
        installOpenArchive(source, payload, signature, isCancelled)
    }

    private fun installOpenArchive(
        archive: InputStream,
        payload: ByteArray?,
        signature: ByteArray?,
        isCancelled: () -> Boolean,
    ): Boolean {
        if (trustedKey == null || payload == null || signature == null ||
            applicationId != APPROVED_APPLICATION_ID ||
            payload.size !in 1..MAX_DESCRIPTOR_BYTES || signature.size !in 256..512
        ) return false

        val now = nowEpochSeconds() ?: return false
        if (!directory.isDirectory && !directory.mkdirs()) return false
        if (Files.isSymbolicLink(directory.toPath())) return false
        val activeBeforeInstall = activeDirectory()
        if (File(directory, ACTIVE_POINTER).exists() && activeBeforeInstall == null) return false
        if (activeBeforeInstall != null && readLastTime(activeBeforeInstall, now) == null) return false
        val staging = File(directory, ".approval-${System.nanoTime()}")
        if (!staging.mkdir()) return false
        try {
            val archiveFile = File(staging, ARCHIVE_NAME)
            copyBounded(archive, archiveFile, isCancelled)
            val details = inspectArchive(archiveFile, isCancelled) ?: return false
            ensureStorage(Math.addExact(details.expandedBytes, MIN_FREE_SPACE_RESERVE_BYTES))
            if (!PrivateTestApprovalVerifier.verify(
                    payload,
                    signature,
                    trustedKey,
                    applicationId,
                    details.archiveSha256,
                    details.manifestSha256,
                    now,
                )
            ) return false
            writeSynced(File(staging, PAYLOAD_NAME), payload)
            writeSynced(File(staging, SIGNATURE_NAME), signature)
            writeSynced(File(staging, CLOCK_NAME), "$now\n".toByteArray(Charsets.US_ASCII))
            return replaceActive(staging)
        } catch (_: Exception) {
            return false
        } finally {
            if (staging.exists()) staging.deleteRecursively()
        }
    }

    @Synchronized
    fun <T> useVerifiedArchive(
        isCancelled: () -> Boolean = { false },
        beforeGraphValidation: (File) -> T,
    ): T? {
        if (trustedKey == null || applicationId != APPROVED_APPLICATION_ID) return null
        val now = nowEpochSeconds() ?: return null
        if (Files.isSymbolicLink(directory.toPath())) return null
        val active = activeDirectory() ?: return null
        val archive = revalidate(active, now, isCancelled) ?: return null
        if (!writeClock(active, now)) return null
        return beforeGraphValidation(archive)
    }

    private data class VerifiedArchive(
        val archive: File,
        val archiveSha256: String,
        val manifestSha256: String,
        val expandedBytes: Long,
    )

    private fun revalidate(
        root: File,
        now: Long,
        isCancelled: () -> Boolean = { false },
    ): File? {
        return try {
            if (!root.isDirectory || Files.isSymbolicLink(root.toPath())) return null
            val archive = File(root, ARCHIVE_NAME)
            val payloadFile = File(root, PAYLOAD_NAME)
            val signatureFile = File(root, SIGNATURE_NAME)
            val clockFile = File(root, CLOCK_NAME)
            if (listOf(archive, payloadFile, signatureFile, clockFile).any {
                    Files.isSymbolicLink(it.toPath()) || !it.isFile ||
                        it.canonicalFile.parentFile != root.canonicalFile
                }
            ) return null
            if (root.list()?.toSet() != STORED_FILES) return null
            if (readLastTime(root, now) == null) return null
            val payload = readBounded(payloadFile, MAX_DESCRIPTOR_BYTES)
            val signature = readBounded(signatureFile, MAX_SIGNATURE_BYTES)
            val details = inspectArchive(archive, isCancelled) ?: return null
            ensureStorage(Math.addExact(details.expandedBytes, MIN_FREE_SPACE_RESERVE_BYTES))
            if (!PrivateTestApprovalVerifier.verify(
                    payload,
                    signature,
                    trustedKey,
                    applicationId,
                    details.archiveSha256,
                    details.manifestSha256,
                    now,
                )
            ) return null
            details.archive
        } catch (_: Exception) {
            null
        }
    }

    private fun inspectArchive(archive: File, isCancelled: () -> Boolean): VerifiedArchive? {
        if (!archive.isFile || archive.length() !in 1..MAX_ARCHIVE_BYTES) return null
        val archiveHash = sha256(archive, isCancelled)
        val seen = mutableSetOf<String>()
        var expanded = 0L
        var manifest: ByteArray? = null
        val digests = mutableMapOf<String, String>()
        ZipInputStream(FileInputStream(archive)).use { zip ->
            val buffer = ByteArray(32 * 1024)
            while (true) {
                checkNotCancelled(isCancelled)
                val entry = zip.nextEntry ?: break
                val name = entry.name
                if (entry.isDirectory || name !in ARTIFACTS || !seen.add(name)) return null
                val digest = MessageDigest.getInstance("SHA-256")
                val output = if (name == MANIFEST_NAME) ByteArrayOutputStream() else null
                var entryBytes = 0L
                while (true) {
                    checkNotCancelled(isCancelled)
                    val count = zip.read(buffer)
                    if (count < 0) break
                    entryBytes = Math.addExact(entryBytes, count.toLong())
                    expanded = Math.addExact(expanded, count.toLong())
                    if (entryBytes > MAX_ARTIFACT_BYTES || expanded > MAX_EXPANDED_BYTES) return null
                    if (name == MANIFEST_NAME && entryBytes > MAX_MANIFEST_BYTES) return null
                    digest.update(buffer, 0, count)
                    output?.write(buffer, 0, count)
                }
                digests[name] = digest.digest().toHex()
                if (output != null) manifest = output.toByteArray()
                zip.closeEntry()
            }
        }
        if (seen != ARTIFACTS) return null
        val manifestBytes = manifest ?: return null
        val manifestHash = sha256(manifestBytes)
        if (!validateManifest(manifestBytes, digests)) return null
        return VerifiedArchive(archive, archiveHash, manifestHash, expanded)
    }

    private fun validateManifest(bytes: ByteArray, actualDigests: Map<String, String>): Boolean {
        val json = JSONObject(bytes.toString(Charsets.UTF_8))
        if (json.getString("profile") != APPROVED_PROFILE ||
            json.getString("model_id") != APPROVED_MODEL_ID ||
            json.getString("checkpoint_sha256") != APPROVED_CHECKPOINT ||
            json.getString("source_url") !in APPROVED_SOURCES ||
            json.getString("image_preprocessing") != IMAGE_PREPROCESSING ||
            json.getString("image_loader_profile") != IMAGE_LOADER_PROFILE ||
            json.getString("tokenizer_profile") != TOKENIZER_PROFILE ||
            json.getString("text_normalization") != TEXT_NORMALIZATION ||
            json.getString("exporter") != EXPORTER ||
            json.getString("open_clip_version") != OPEN_CLIP_VERSION ||
            json.getString("torch_version") != TORCH_VERSION ||
            json.getString("onnx_version") != ONNX_VERSION ||
            json.getInt("opset") != 17 ||
            json.getInt("embedding_dimensions") != 512 ||
            json.getInt("input_size") != 224 ||
            json.getInt("context_length") != 77 ||
            json.getLong("start_token") != 49406L ||
            json.getLong("end_token") != 49407L ||
            json.getLong("pad_token") != 0L ||
            !json.getString("name").isSafeDisplayText(80) ||
            !json.getString("version").isSafeDisplayText(80) ||
            !json.getString("license_expression").isSafeDisplayText(128)
        ) return false
        if (!json.getJSONArray("image_shape").longsEqual(1, 3, 224, 224) ||
            !json.getJSONArray("text_shape").longsEqual(1, 77) ||
            !json.getJSONArray("mean").doublesEqual(0.48145466, 0.4578275, 0.40821073) ||
            !json.getJSONArray("std").doublesEqual(0.26862954, 0.26130258, 0.27577711)
        ) return false
        listOf("image_input", "image_output", "text_input", "text_output").forEach {
            val tensorName = json.getString(it)
            if (tensorName.isBlank() || tensorName.length > 128) return false
        }
        val declared = json.getJSONObject("sha256")
        if (declared.length() != ARTIFACTS.size - 1) return false
        ARTIFACTS.filterNot { it == MANIFEST_NAME }.forEach { name ->
            if (declared.optString(name) != actualDigests[name]) return false
        }
        return true
    }

    private fun org.json.JSONArray.longsEqual(vararg expected: Long): Boolean =
        length() == expected.size && expected.indices.all { getLong(it) == expected[it] }

    private fun org.json.JSONArray.doublesEqual(vararg expected: Double): Boolean =
        length() == expected.size && expected.indices.all {
            kotlin.math.abs(getDouble(it) - expected[it]) < 0.00000001
        }

    private fun String.isSafeDisplayText(maxLength: Int): Boolean =
        isNotBlank() && length in 1..maxLength && none {
            it.isISOControl() || it.code in 0x202a..0x202e || it.code in 0x2066..0x2069
        }

    private fun readLastTime(root: File, now: Long): Long? {
        if (!root.isDirectory || Files.isSymbolicLink(root.toPath())) return null
        val clock = File(root, CLOCK_NAME)
        if (Files.isSymbolicLink(clock.toPath()) || !clock.isFile ||
            clock.canonicalFile.parentFile != root.canonicalFile
        ) return null
        val stored = clock.readText(Charsets.US_ASCII).removeSuffix("\n")
        if (!stored.matches(CLOCK_PATTERN)) return null
        val lastObserved = stored.toLong()
        return lastObserved.takeIf { now >= it }
    }

    private fun replaceActive(staging: File): Boolean {
        val previous = activeDirectory()
        val generation = File(directory, "$GENERATION_PREFIX${java.util.UUID.randomUUID()}")
        if (!staging.renameTo(generation)) return false
        val temporary = File(directory, ".$ACTIVE_POINTER-${System.nanoTime()}")
        return try {
            writeSynced(temporary, "${generation.name}\n".toByteArray(Charsets.US_ASCII))
            Files.move(
                temporary.toPath(),
                File(directory, ACTIVE_POINTER).toPath(),
                StandardCopyOption.ATOMIC_MOVE,
                StandardCopyOption.REPLACE_EXISTING,
            )
            if (previous != null) runCatching { previous.deleteRecursively() }
            true
        } catch (_: Exception) {
            temporary.delete()
            generation.deleteRecursively()
            false
        }
    }

    private fun activeDirectory(): File? {
        val pointer = File(directory, ACTIVE_POINTER)
        if (!pointer.exists()) return null
        if (Files.isSymbolicLink(pointer.toPath()) || !pointer.isFile) return null
        val name = pointer.readText(Charsets.US_ASCII).removeSuffix("\n")
        if (!name.matches(GENERATION_PATTERN)) return null
        val active = File(directory, name)
        if (Files.isSymbolicLink(active.toPath()) || !active.isDirectory ||
            active.canonicalFile.parentFile != directory.canonicalFile
        ) return null
        return active
    }

    private fun writeClock(root: File, now: Long): Boolean {
        val temporary = File(root, ".$CLOCK_NAME-${System.nanoTime()}")
        return try {
            writeSynced(temporary, "$now\n".toByteArray(Charsets.US_ASCII))
            Files.move(
                temporary.toPath(),
                File(root, CLOCK_NAME).toPath(),
                StandardCopyOption.ATOMIC_MOVE,
                StandardCopyOption.REPLACE_EXISTING,
            )
            true
        } catch (_: Exception) {
            temporary.delete()
            false
        }
    }

    private fun copyBounded(input: InputStream, output: File, isCancelled: () -> Boolean) {
        val out = FileOutputStream(output)
        out.use { sink ->
            val buffer = ByteArray(64 * 1024)
            var total = 0L
            while (true) {
                checkNotCancelled(isCancelled)
                val count = input.read(buffer)
                if (count < 0) break
                total = Math.addExact(total, count.toLong())
                if (total > MAX_ARCHIVE_BYTES) throw IOException("Approval archive is too large")
                ensureStorage(Math.addExact(count.toLong(), MIN_FREE_SPACE_RESERVE_BYTES))
                sink.write(buffer, 0, count)
            }
            sink.fd.sync()
        }
    }

    private fun readBounded(file: File, max: Int): ByteArray {
        if (file.length() !in 1..max.toLong()) throw IOException("Invalid approval file size")
        return file.inputStream().use { input ->
            val output = ByteArrayOutputStream()
            val buffer = ByteArray(4096)
            var total = 0
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                total = Math.addExact(total, count)
                if (total > max) throw IOException("Approval file exceeds size limit")
                output.write(buffer, 0, count)
            }
            output.toByteArray()
        }
    }

    private fun writeSynced(file: File, bytes: ByteArray) {
        FileOutputStream(file).use { output ->
            output.write(bytes)
            output.fd.sync()
        }
    }

    private fun sha256(file: File, isCancelled: () -> Boolean): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(64 * 1024)
            while (true) {
                checkNotCancelled(isCancelled)
                val count = input.read(buffer)
                if (count < 0) break
                digest.update(buffer, 0, count)
            }
        }
        return digest.digest().toHex()
    }

    private fun sha256(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes).toHex()

    private fun ensureStorage(requiredBytes: Long) {
        if (requiredBytes < 0 || usableSpaceBytes(directory) < requiredBytes) {
            throw IOException("Not enough private storage to retain the approved model archive")
        }
    }

    private fun checkNotCancelled(isCancelled: () -> Boolean) {
        if (isCancelled() || Thread.currentThread().isInterrupted) {
            throw CancellationException("Private model approval check cancelled")
        }
    }

    private fun ByteArray.toHex(): String =
        joinToString("") { "%02x".format(it.toInt() and 0xff) }

    companion object {
        private const val APPROVED_APPLICATION_ID = "org.peppey.fotoatlas.privatetest"
        private const val APPROVED_PROFILE = "fotoatlas.android-onnx.v1"
        private const val APPROVED_MODEL_ID = "open_clip:ViT-B-32:laion2b_s34b_b79k"
        private const val APPROVED_CHECKPOINT =
            "ac4f8c4b88af6d963118cbf40ad93176d092abbedfcb752601ae1866352656e6"
        private const val IMAGE_PREPROCESSING =
            "rgb-white-short-edge-bilinear-center-crop-mean-std-v1"
        private const val IMAGE_LOADER_PROFILE = "android-bitmapfactory-sampled-exif-transpose-v1"
        private const val TOKENIZER_PROFILE = "fotoatlas.byte-bpe-lowercase-whitespace-v1"
        private const val TEXT_NORMALIZATION = "unicode-lowercase-whitespace-delimited-v1"
        private const val EXPORTER = "fotoatlas-android-export/1.0.0"
        private const val OPEN_CLIP_VERSION = "2.24.0"
        private const val TORCH_VERSION = "2.10.0"
        private const val ONNX_VERSION = "1.21.0"
        private const val SOURCE =
            "https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
        private const val CHECKPOINT_SOURCE =
            "https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K/blob/main/open_clip_model.safetensors"
        private val APPROVED_SOURCES = setOf(SOURCE, CHECKPOINT_SOURCE)
        private const val ARCHIVE_NAME = "model.zip"
        private const val PAYLOAD_NAME = "approval.payload"
        private const val SIGNATURE_NAME = "approval.signature"
        private const val CLOCK_NAME = "last-observed-time"
        private const val ACTIVE_POINTER = "active-approval"
        private const val GENERATION_PREFIX = "approval-data-"
        private const val MANIFEST_NAME = "manifest.json"
        private const val MAX_ARCHIVE_BYTES = 1024L * 1024 * 1024
        private const val MAX_ARTIFACT_BYTES = 512L * 1024 * 1024
        private const val MAX_EXPANDED_BYTES = 1025L * 1024 * 1024
        private const val MAX_MANIFEST_BYTES = 64 * 1024
        private const val MAX_DESCRIPTOR_BYTES = 2048
        private const val MAX_SIGNATURE_BYTES = 512
        private const val MIN_FREE_SPACE_RESERVE_BYTES = 16L * 1024 * 1024
        private val CLOCK_PATTERN = Regex("[1-9][0-9]{0,9}")
        private val GENERATION_PATTERN =
            Regex("approval-data-[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")
        private val ARTIFACTS = setOf(
            MANIFEST_NAME, "image.onnx", "text.onnx", "vocab.json", "merges.txt",
        )
        private val STORED_FILES =
            setOf(ARCHIVE_NAME, PAYLOAD_NAME, SIGNATURE_NAME, CLOCK_NAME)

    }

}
