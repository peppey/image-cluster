package org.peppey.fotoatlas

import ai.onnxruntime.NodeInfo
import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.graphics.Bitmap
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.security.MessageDigest
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.net.URI
import java.util.concurrent.CancellationException
import java.util.zip.ZipInputStream
import java.util.Locale

private fun privateStorageFailure(cause: IOException): IOException =
    IOException(
        "Could not write model files to app-private storage; check available space and retry",
        cause,
    )

internal data class ModelManifest(
    val name: String,
    val version: String,
    val modelId: String,
    val checkpointSha256: String,
    val sourceUrl: String,
    val licenseExpression: String,
    val exporter: String,
    val embeddingDimensions: Int,
    val imageInput: String,
    val imageOutput: String,
    val imageShape: LongArray,
    val textInput: String,
    val textOutput: String,
    val textShape: LongArray,
    val contextLength: Int,
    val startToken: Long,
    val endToken: Long,
    val padToken: Long,
    val inputSize: Int,
    val mean: FloatArray,
    val std: FloatArray,
    val digests: Map<String, String>,
    val profileHash: String,
) {
    companion object {
        private const val PROFILE = "fotoatlas.android-onnx.v1"
        private const val PREPROCESSING = "rgb-white-short-edge-bilinear-center-crop-mean-std-v1"
        private const val TOKENIZER = "fotoatlas.byte-bpe-lowercase-whitespace-v1"
        internal const val MAX_MANIFEST_BYTES = 64 * 1024
        private const val MAX_IMAGE_ELEMENTS = 3L * 1024 * 1024
        private val allowedArtifacts = setOf(
            "image.onnx",
            "text.onnx",
            "vocab.json",
            "merges.txt",
        )

        fun parse(bytes: ByteArray): ModelManifest {
            require(bytes.size <= MAX_MANIFEST_BYTES)
            val json = JSONObject(bytes.toString(Charsets.UTF_8))
            require(json.getString("profile") == PROFILE) { "Unbekanntes Modellprofil" }
            require(json.getString("image_preprocessing") == PREPROCESSING) {
                "Unbekannte Bildvorverarbeitung"
            }
            require(json.getString("image_loader_profile") ==
                "android-bitmapfactory-sampled-exif-transpose-v1") {
                "Unbekannter Bildladepfad"
            }
            require(json.getString("tokenizer_profile") == TOKENIZER) {
                "Unbekanntes Tokenizer-Profil"
            }
            require(json.getString("text_normalization") == "unicode-lowercase-whitespace-delimited-v1") {
                "Unbekannte Textnormalisierung"
            }
            val sourceUrl = json.getString("source_url")
            val parsedSource = URI.create(sourceUrl)
            require(parsedSource.scheme == "https" && !parsedSource.host.isNullOrBlank() &&
                parsedSource.rawUserInfo == null && parsedSource.rawQuery == null &&
                parsedSource.rawFragment == null && sourceUrl.length <= 2048 &&
                !hasUnsafeDisplayCharacters(sourceUrl))
            val checkpointHash = json.getString("checkpoint_sha256")
            require(checkpointHash.matches(Regex("[0-9a-f]{64}")))
            val licenseExpression = json.getString("license_expression")
            require(licenseExpression.length in 1..128 && licenseExpression.isNotBlank() &&
                !hasUnsafeDisplayCharacters(licenseExpression))
            require(json.getString("exporter") == "fotoatlas-android-export/1.0.0")
            require(json.getString("open_clip_version") == "2.24.0")
            require(json.getString("torch_version") == "2.10.0")
            require(json.getString("onnx_version") == "1.21.0")
            require(json.getInt("opset") == 17)
            val digestsObject = json.getJSONObject("sha256")
            val digests = allowedArtifacts.associateWith { file ->
                digestsObject.getString(file).also {
                    require(it.matches(Regex("[0-9a-f]{64}"))) { "Ungültiger Artefakt-Hash" }
                }
            }
            require(digestsObject.length() == allowedArtifacts.size)
            val dimensions = json.getInt("embedding_dimensions")
            val contextLength = json.getInt("context_length")
            val inputSize = json.getInt("input_size")
            require(dimensions in 1..4096 && contextLength in 2..256 && inputSize in 32..1024)
            val mean = json.getJSONArray("mean").let { values ->
                require(values.length() == 3)
                FloatArray(3) { values.getDouble(it).toFloat().also { value -> require(value.isFinite()) } }
            }
            val std = json.getJSONArray("std").let { values ->
                require(values.length() == 3)
                FloatArray(3) { values.getDouble(it).toFloat().also { value -> require(value > 0f) } }
            }
            val imageShape = shape(json.getJSONArray("image_shape"), MAX_IMAGE_ELEMENTS)
            val textShape = shape(json.getJSONArray("text_shape"), 256)
            require(imageShape.size == 4 && imageShape[0] == 1L &&
                imageShape[1] == 3L && imageShape[2] == inputSize.toLong() &&
                imageShape[3] == inputSize.toLong())
            require(textShape.contentEquals(longArrayOf(1L, contextLength.toLong())))
            val identityBytes = buildString {
                append(PROFILE).append('\n')
                append(json.toString()).append('\n')
                digests.toSortedMap().forEach { (name, hash) -> append(name).append(':').append(hash).append('\n') }
            }.toByteArray(Charsets.UTF_8)
            return ModelManifest(
                name = json.getString("name").also {
                    require(it.length in 1..80 && it.isNotBlank() && !hasUnsafeDisplayCharacters(it))
                },
                version = json.getString("version").also {
                    require(it.length in 1..80 && it.isNotBlank() && !hasUnsafeDisplayCharacters(it))
                },
                modelId = json.getString("model_id").take(160).also {
                    require(it == "open_clip:ViT-B-32:laion2b_s34b_b79k")
                },
                checkpointSha256 = checkpointHash,
                sourceUrl = sourceUrl,
                licenseExpression = licenseExpression,
                exporter = json.getString("exporter"),
                embeddingDimensions = dimensions,
                imageInput = json.getString("image_input").also { require(it.isNotBlank() && it.length <= 128) },
                imageOutput = json.getString("image_output").also { require(it.isNotBlank() && it.length <= 128) },
                imageShape = imageShape,
                textInput = json.getString("text_input").also { require(it.isNotBlank() && it.length <= 128) },
                textOutput = json.getString("text_output").also { require(it.isNotBlank() && it.length <= 128) },
                textShape = textShape,
                contextLength = contextLength,
                startToken = json.getLong("start_token").also { require(it >= 0) },
                endToken = json.getLong("end_token").also { require(it >= 0) },
                padToken = json.getLong("pad_token").also { require(it >= 0) },
                inputSize = inputSize,
                mean = mean,
                std = std,
                digests = digests,
                profileHash = sha256(identityBytes),
            )
        }

        private fun shape(values: org.json.JSONArray, maxElements: Long): LongArray {
            require(values.length() in 1..8)
            val result = LongArray(values.length()) { index ->
                values.getLong(index).also { require(it in 1..maxElements) }
            }
            require(result.fold(1L) { product, size -> Math.multiplyExact(product, size) } <= maxElements)
            return result
        }

        private fun hasUnsafeDisplayCharacters(value: String): Boolean = value.any {
            it.isISOControl() || it.code in 0x202a..0x202e || it.code in 0x2066..0x2069
        }

        private fun sha256(bytes: ByteArray): String =
            MessageDigest.getInstance("SHA-256").digest(bytes)
                .joinToString("") { "%02x".format(it.toInt() and 0xff) }
    }
}

internal data class InstalledModel(val root: File, val manifest: ModelManifest)

internal data class ModelBundlePreview(
    val archive: File,
    val archiveBytes: Long,
    val archiveSha256: String,
    val manifest: ModelManifest,
) : AutoCloseable {
    override fun close() {
        archive.delete()
    }
}

internal class OnnxClipEncoder(private val model: InstalledModel) : AutoCloseable {
    private val environment = OrtEnvironment.getEnvironment()
    private val sessionOptions = OrtSession.SessionOptions().apply { setIntraOpNumThreads(1) }
    private val imageSession = environment.createSession(
        File(model.root, "image.onnx").path,
        sessionOptions,
    )
    private val textSession = environment.createSession(
        File(model.root, "text.onnx").path,
        sessionOptions,
    )
    private val tokenizer = ClipBpeTokenizer(
        File(model.root, "vocab.json").readBytes(),
        File(model.root, "merges.txt").readBytes(),
        model.manifest,
    )

    fun encodeImage(bitmap: android.graphics.Bitmap): FloatArray {
        return encodeImageTensor(preprocessImage(bitmap))
    }

    internal fun preprocessImage(bitmap: android.graphics.Bitmap): FloatArray {
        val manifest = model.manifest
        val scale = manifest.inputSize.toFloat() / minOf(bitmap.width, bitmap.height)
        val scaledWidth = (bitmap.width * scale).toInt().coerceAtLeast(manifest.inputSize)
        val scaledHeight = (bitmap.height * scale).toInt().coerceAtLeast(manifest.inputSize)
        val resized = android.graphics.Bitmap.createScaledBitmap(bitmap, scaledWidth, scaledHeight, true)
        val scaled = android.graphics.Bitmap.createBitmap(
            resized,
            (scaledWidth - manifest.inputSize) / 2,
            (scaledHeight - manifest.inputSize) / 2,
            manifest.inputSize,
            manifest.inputSize,
        )
        if (resized !== bitmap && resized !== scaled) resized.recycle()
        val input = FloatArray(3 * manifest.inputSize * manifest.inputSize)
        for (y in 0 until manifest.inputSize) {
            for (x in 0 until manifest.inputSize) {
                val pixel = scaled.getPixel(x, y)
                val offset = y * manifest.inputSize + x
                ModelImagePreprocessor.writeNormalizedArgb(
                    pixel,
                    manifest.mean,
                    manifest.std,
                    input,
                    offset,
                    manifest.inputSize * manifest.inputSize,
                )
            }
        }
        if (scaled !== bitmap) scaled.recycle()
        return input
    }

    internal fun encodeImageTensor(input: FloatArray): FloatArray =
        normalize(runFloatInput(
            imageSession,
            model.manifest.imageInput,
            model.manifest.imageOutput,
            input,
            model.manifest.imageShape,
        ))

    fun encodeText(text: String): FloatArray {
        require(text.isNotBlank())
        return encodeTextTokens(tokenize(text))
    }

    internal fun tokenize(text: String): LongArray = tokenizer.encode(text)

    internal fun encodeTextTokens(tokenIds: LongArray): FloatArray {
        require(tokenIds.size == model.manifest.contextLength)
        val input = ai.onnxruntime.OnnxTensor.createTensor(
            environment,
            java.nio.LongBuffer.wrap(tokenIds),
            model.manifest.textShape,
        )
        input.use { tensor ->
            textSession.run(mapOf(model.manifest.textInput to tensor)).use { result ->
                return normalize(flatten(result.get(model.manifest.textOutput).orElseThrow().value))
            }
        }
    }

    private fun runFloatInput(
        session: OrtSession,
        inputName: String,
        outputName: String,
        input: FloatArray,
        shape: LongArray,
    ): FloatArray {
        require(input.size.toLong() == shape.fold(1L, Long::times))
        val tensor = ai.onnxruntime.OnnxTensor.createTensor(
            environment,
            java.nio.FloatBuffer.wrap(input),
            shape,
        )
        tensor.use { value ->
            session.run(mapOf(inputName to value)).use { result ->
                return flatten(result.get(outputName).orElseThrow().value)
            }
        }
    }

    private fun flatten(value: Any?): FloatArray {
        val result = ArrayList<Float>()
        fun visit(item: Any?) {
            when (item) {
                is Float -> result += item
                is Number -> result += item.toFloat()
                is Array<*> -> item.forEach(::visit)
                is FloatArray -> item.forEach(result::add)
                is DoubleArray -> item.forEach { result += it.toFloat() }
                else -> error("Unsupported ONNX output value")
            }
        }
        visit(value)
        require(result.size == model.manifest.embeddingDimensions)
        return result.toFloatArray()
    }

    private fun normalize(vector: FloatArray): FloatArray {
        require(vector.size == model.manifest.embeddingDimensions)
        return VectorMath.normalize(vector)
    }

    override fun close() {
        imageSession.close()
        textSession.close()
        sessionOptions.close()
    }
}

internal class ClipBpeTokenizer(
    private val vocabulary: Map<String, Long>,
    mergeLines: List<String>,
    private val manifest: ModelManifest,
) {
    constructor(vocabularyBytes: ByteArray, mergesBytes: ByteArray, manifest: ModelManifest) : this(
        parseVocabulary(vocabularyBytes),
        mergesBytes.toString(Charsets.UTF_8).lineSequence().drop(1).toList(),
        manifest,
    )

    private val mergeRanks = mergeLines
        .filter { it.isNotBlank() }
        .mapIndexed { rank, line ->
            val parts = line.trim().split(Regex("\\s+"))
            require(parts.size == 2)
            (parts[0] + "\u0000" + parts[1]) to rank
        }.toMap()
    private val byteEncoder = makeByteEncoder()

    fun encode(text: String): LongArray {
        val ids = mutableListOf(manifest.startToken)
        BASIC_TOKEN_PATTERN.findAll(text.lowercase(Locale.ROOT)).forEach { match ->
            val encoded = match.value.toByteArray(Charsets.UTF_8)
                .joinToString("") { byteEncoder[it.toInt() and 0xff].toString() }
            bpe(encoded).forEach { token ->
                ids += vocabulary[token] ?: error("Tokenizer vocabulary is incomplete")
            }
        }
        ids += manifest.endToken
        require(ids.size <= manifest.contextLength) { "Text exceeds model context length" }
        while (ids.size < manifest.contextLength) ids += manifest.padToken
        return ids.toLongArray()
    }

    private fun bpe(encoded: String): List<String> {
        val piecesWithEndOfWord = encoded.map(Char::toString).toMutableList()
        piecesWithEndOfWord[piecesWithEndOfWord.lastIndex] += "</w>"
        var pieces = piecesWithEndOfWord
        while (pieces.size > 1) {
            val candidate = pieces.zipWithNext().mapIndexedNotNull { index, pair ->
                mergeRanks[pair.first + "\u0000" + pair.second]?.let { index to it }
            }.minByOrNull { it.second } ?: break
            val next = mutableListOf<String>()
            var index = 0
            while (index < pieces.size) {
                if (index == candidate.first) {
                    next += pieces[index] + pieces[index + 1]
                    index += 2
                } else {
                    next += pieces[index]
                    index++
                }
            }
            pieces = next
        }
        return pieces
    }

    private fun makeByteEncoder(): Array<Char> {
        val kept = mutableListOf<Int>()
        for (value in 33..126) kept += value
        for (value in 161..172) kept += value
        for (value in 174..255) kept += value
        val missing = (0..255).filterNot(kept::contains)
        val result = Array(256) { '\u0000' }
        kept.forEach { result[it] = it.toChar() }
        missing.forEachIndexed { index, value -> result[value] = (256 + index).toChar() }
        return result
    }

    companion object {
        private val BASIC_TOKEN_PATTERN =
            Regex("(?i:'s|'t|'re|'ve|'m|'ll|'d)|[\\p{L}]+|[\\p{N}]|[^\\s\\p{L}\\p{N}]+")

        private fun parseVocabulary(bytes: ByteArray): Map<String, Long> {
            val json = JSONObject(bytes.toString(Charsets.UTF_8))
            val entries = mutableMapOf<String, Long>()
            val keys = json.keys()
            while (keys.hasNext()) {
                val key = keys.next()
                entries[key] = json.getLong(key)
            }
            return entries
        }
    }
}

internal object ModelImagePreprocessor {
    fun writeNormalizedArgb(
        pixel: Int,
        mean: FloatArray,
        std: FloatArray,
        destination: FloatArray,
        offset: Int,
        planeSize: Int,
    ) {
        require(mean.size == 3 && std.size == 3 && offset in 0 until planeSize)
        require(destination.size >= planeSize * 3)
        val alpha = (pixel ushr 24) and 0xff
        val channels = intArrayOf(
            (pixel ushr 16) and 0xff,
            (pixel ushr 8) and 0xff,
            pixel and 0xff,
        )
        for (channel in 0..2) {
            val composite = (channels[channel] * alpha + 255 * (255 - alpha) + 127) / 255
            destination[channel * planeSize + offset] =
                (composite / 255f - mean[channel]) / std[channel]
        }
    }
}

internal object StandardOpenClipIdentity {
    const val MODEL_ID = "open_clip:ViT-B-32:laion2b_s34b_b79k"
    const val CHECKPOINT_SHA256 =
        "ac4f8c4b88af6d963118cbf40ad93176d092abbedfcb752601ae1866352656e6"
    const val SOURCE_URL =
        "https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
    const val CHECKPOINT_SOURCE_URL =
        "https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K/blob/main/open_clip_model.safetensors"

    fun requireApproved(manifest: ModelManifest) {
        require(manifest.modelId == MODEL_ID &&
            manifest.checkpointSha256 == CHECKPOINT_SHA256 &&
            (manifest.sourceUrl == SOURCE_URL || manifest.sourceUrl == CHECKPOINT_SOURCE_URL) &&
            manifest.embeddingDimensions == 512 &&
            manifest.imageShape.contentEquals(longArrayOf(1, 3, 224, 224)) &&
            manifest.textShape.contentEquals(longArrayOf(1, 77)) &&
            manifest.contextLength == 77 &&
            manifest.inputSize == 224 &&
            manifest.startToken == 49406L &&
            manifest.endToken == 49407L &&
            manifest.padToken == 0L &&
            manifest.mean.contentEquals(floatArrayOf(0.48145466f, 0.4578275f, 0.40821073f)) &&
            manifest.std.contentEquals(floatArrayOf(0.26862954f, 0.26130258f, 0.27577711f)) &&
            manifest.exporter == "fotoatlas-android-export/1.0.0"
        ) { "Das Paket ist kein freigegebenes Standardmodell" }
    }
}

internal class ModelBundleImporter(
    private val modelsDirectory: File,
    private val usableSpaceBytes: (File) -> Long = { it.usableSpace },
) {
    fun inspect(
        input: InputStream,
        isCancelled: () -> Boolean = { false },
    ): ModelBundlePreview = input.use { source ->
        checkNotCancelled(isCancelled)
        require(modelsDirectory.isDirectory || modelsDirectory.mkdirs())
        ensureStorage(MIN_FREE_SPACE_RESERVE_BYTES)
        val archive = try {
            File.createTempFile(".preview-", ".zip", modelsDirectory)
        } catch (failure: IOException) {
            throw privateStorageFailure(failure)
        }
        try {
            copyBounded(source, archive, MAX_ARCHIVE_BYTES, isCancelled)
            val inspection = inspectArchive(archive, isCancelled)
            ModelBundlePreview(archive, archive.length(), sha256(archive, isCancelled), inspection.manifest)
        } catch (failure: Exception) {
            archive.delete()
            throw failure
        }
    }

    fun cleanupAbandonedPreviews() {
        modelsDirectory.listFiles { file ->
            file.name.startsWith(".preview-") && file.name.endsWith(".zip")
        }?.forEach(File::delete)
    }

    /** Both the setup and reload paths require the same independently anchored authority. */
    private fun applicationApprovalStore(runtimeApplicationId: String): PrivateTestApprovalStore? {
        if (!BuildConfig.REAL_MODEL_PROVISIONING_ENABLED ||
            runtimeApplicationId != BuildConfig.APPLICATION_ID ||
            runtimeApplicationId != PrivateTestApprovalStore.APPROVED_APPLICATION_ID
        ) return null
        val trustedKey = independentlyConfiguredPublicKey() ?: return null
        return PrivateTestApprovalStore(
            modelsDirectory, trustedPublicKeySpki = trustedKey, applicationId = runtimeApplicationId,
            nowEpochSeconds = { System.currentTimeMillis() / 1000 },
            usableSpaceBytes = usableSpaceBytes,
        )
    }

    // Deliberately unavailable: never derive the key from any of the three selected files.
    private fun independentlyConfiguredPublicKey(): ByteArray? = null

    fun isApplicationModelSetupAvailable(runtimeApplicationId: String): Boolean =
        applicationApprovalStore(runtimeApplicationId) != null

    /** The gate is checked before invoking any provider stream, including descriptor/signature. */
    fun installApplicationModel(
        runtimeApplicationId: String,
        openArchive: () -> InputStream,
        openDescriptor: () -> InputStream,
        openSignature: () -> InputStream,
        isCancelled: () -> Boolean = { false },
    ): Boolean = applicationApprovalStore(runtimeApplicationId)?.installFromInputs(
        openArchive, openDescriptor, openSignature, isCancelled,
    ) ?: false

    /** Application entry point: only the signed private-test generation may be selected. */
    fun <T> useApplicationModel(
        runtimeApplicationId: String,
        isCancelled: () -> Boolean = { false },
        useModel: (InstalledModel) -> T,
    ): T? = applicationApprovalStore(runtimeApplicationId)?.useVerifiedModel(isCancelled, useModel)

    fun loadActiveModel(
        isCancelled: () -> Boolean = { false },
        allowSyntheticTestProfiles: Boolean = false,
    ): InstalledModel? {
        checkNotCancelled(isCancelled)
        val pointer = File(modelsDirectory, "active-model")
        if (!pointer.isFile) return null
        val profileHash = pointer.readText(Charsets.US_ASCII)
        require(profileHash.matches(Regex("[0-9a-f]{64}"))) { "Active model pointer is invalid" }
        val root = File(modelsDirectory, profileHash)
        require(root.isDirectory)
        val manifest = ModelManifest.parse(File(root, "manifest.json").readBytes())
        require(manifest.profileHash == profileHash) { "Model profile identity does not match" }
        if (!allowSyntheticTestProfiles || !BuildConfig.DEBUG) {
            StandardOpenClipIdentity.requireApproved(manifest)
        }
        manifest.digests.forEach { (name, expected) ->
            require(sha256(File(root, name)) == expected) { "Installed model artifact is damaged" }
        }
        validateSessions(manifest, root, isCancelled)
        return InstalledModel(root, manifest)
    }

    fun import(
        input: InputStream,
        expectedArchiveSha256: String,
        isCancelled: () -> Boolean = { false },
        allowSyntheticTestProfiles: Boolean = false,
    ): InstalledModel = input.use {
        importVerified(it, expectedArchiveSha256, isCancelled, allowSyntheticTestProfiles)
    }

    fun import(
        preview: ModelBundlePreview,
        expectedArchiveSha256: String,
        isCancelled: () -> Boolean = { false },
        allowSyntheticTestProfiles: Boolean = false,
    ): InstalledModel = try {
        checkNotCancelled(isCancelled)
        require(preview.archive.parentFile?.canonicalFile == modelsDirectory.canonicalFile)
        ensureStorage(MIN_FREE_SPACE_RESERVE_BYTES)
        val staging = File(modelsDirectory, ".import-${System.nanoTime()}")
        check(staging.mkdir()) { "Cannot create private model staging directory; check available storage" }
        try {
            val archive = File(staging, "bundle.zip")
            Files.move(preview.archive.toPath(), archive.toPath())
            importArchive(
                archive,
                staging,
                expectedArchiveSha256,
                isCancelled,
                allowSyntheticTestProfiles,
            )
        } finally {
            if (staging.exists()) staging.deleteRecursively()
        }
    } finally {
        preview.close()
    }

    private fun importVerified(
        input: InputStream,
        expectedArchiveSha256: String,
        isCancelled: () -> Boolean,
        allowSyntheticTestProfiles: Boolean,
    ): InstalledModel {
        checkNotCancelled(isCancelled)
        require(expectedArchiveSha256.matches(Regex("[0-9a-fA-F]{64}"))) {
            "Enter the independently verified SHA-256 fingerprint"
        }
        ensureStorage(MIN_FREE_SPACE_RESERVE_BYTES)
        val staging = File(modelsDirectory, ".import-${System.nanoTime()}")
        check(staging.mkdir()) { "Cannot create private model staging directory; check available storage" }
        try {
            val archive = File(staging, "bundle.zip")
            copyBounded(input, archive, MAX_ARCHIVE_BYTES, isCancelled)
            return importArchive(
                archive,
                staging,
                expectedArchiveSha256,
                isCancelled,
                allowSyntheticTestProfiles,
            )
        } finally {
            if (staging.exists()) staging.deleteRecursively()
        }
    }

    private fun importArchive(
        archive: File,
        staging: File,
        expectedArchiveSha256: String,
        isCancelled: () -> Boolean,
        allowSyntheticTestProfiles: Boolean,
    ): InstalledModel {
        checkNotCancelled(isCancelled)
        require(expectedArchiveSha256.matches(Regex("[0-9a-fA-F]{64}"))) {
            "Enter the independently verified SHA-256 fingerprint"
        }
        require(sha256(archive, isCancelled) == expectedArchiveSha256.lowercase()) {
            "Archive SHA-256 does not match the independently verified fingerprint"
        }
        val inspection = inspectArchive(archive, isCancelled)
        val manifest = extractValidatedModel(
            archive, staging, inspection, isCancelled, allowSyntheticTestProfiles,
        )
        validateSessions(manifest, staging, isCancelled)
        checkNotCancelled(isCancelled)
        archive.delete()
        val modelId = manifest.profileHash
        val destination = File(modelsDirectory, modelId)
        val alreadyInstalled = destination.exists()
        if (alreadyInstalled) {
            manifest.digests.forEach { (name, expected) ->
                require(sha256(File(destination, name), isCancelled) == expected) {
                    "Existing model profile is damaged"
                }
            }
            validateSessions(manifest, destination, isCancelled)
            staging.deleteRecursively()
        } else {
            check(staging.renameTo(destination)) { "Cannot activate imported model" }
        }
        try {
            checkNotCancelled(isCancelled)
            writeActivePointer(modelId)
        } catch (failure: Exception) {
            if (!alreadyInstalled) destination.deleteRecursively()
            throw failure
        }
        return InstalledModel(destination, manifest)
    }

    /** Prepare the signed generation inside its private staging root, without a model pointer. */
    internal fun stageApprovedArchive(
        archive: File,
        destination: File,
        expectedArchiveSha256: String,
        expectedManifestSha256: String,
        isCancelled: () -> Boolean,
        testGraphValidation: ((ModelManifest, File, () -> Boolean) -> Unit)? = null,
    ) {
        checkNotCancelled(isCancelled)
        require(destination.parentFile?.canonicalFile == archive.parentFile?.canonicalFile)
        require(!destination.exists() && destination.mkdir())
        require(sha256(archive, isCancelled) == expectedArchiveSha256)
        val inspection = inspectArchive(archive, isCancelled)
        val manifest = extractValidatedModel(
            archive, destination, inspection, isCancelled, allowSyntheticTestProfiles = false,
        )
        require(sha256(File(destination, "manifest.json"), isCancelled) == expectedManifestSha256)
        validateApprovedGraph(InstalledModel(destination, manifest), isCancelled, testGraphValidation)
    }

    /** Shared graph check, with an explicit debug-only seam for synthetic JVM fixtures. */
    internal fun validateApprovedGraph(
        model: InstalledModel,
        isCancelled: () -> Boolean,
        testGraphValidation: ((ModelManifest, File, () -> Boolean) -> Unit)? = null,
    ) {
        checkNotCancelled(isCancelled)
        StandardOpenClipIdentity.requireApproved(model.manifest)
        if (testGraphValidation != null) {
            check(BuildConfig.DEBUG)
            testGraphValidation(model.manifest, model.root, isCancelled)
        } else {
            validateSessions(model.manifest, model.root, isCancelled)
        }
        checkNotCancelled(isCancelled)
    }

    /** Verify the extracted snapshot still matches the exact signed manifest and artifact hashes. */
    internal fun verifyApprovedSnapshot(
        root: File,
        expectedManifestSha256: String,
        isCancelled: () -> Boolean,
    ): InstalledModel {
        checkNotCancelled(isCancelled)
        require(root.isDirectory && !Files.isSymbolicLink(root.toPath()))
        require(root.list()?.toSet() == ARTIFACT_NAMES)
        ARTIFACT_NAMES.forEach { name ->
            val file = File(root, name)
            require(file.isFile && !Files.isSymbolicLink(file.toPath()) &&
                file.canonicalFile.parentFile == root.canonicalFile)
        }
        val file = File(root, "manifest.json")
        require(file.length() in 1..ModelManifest.MAX_MANIFEST_BYTES.toLong())
        val bytes = file.readBytes()
        require(sha256(bytes) == expectedManifestSha256)
        val manifest = ModelManifest.parse(bytes)
        StandardOpenClipIdentity.requireApproved(manifest)
        manifest.digests.forEach { (name, expected) ->
            val artifact = File(root, name)
            require(artifact.length() <= MAX_ARTIFACT_BYTES)
            require(sha256(artifact, isCancelled) == expected)
        }
        checkNotCancelled(isCancelled)
        return InstalledModel(root, manifest)
    }

    private fun extractValidatedModel(
        archive: File,
        staging: File,
        inspection: ArchiveInspection,
        isCancelled: () -> Boolean,
        allowSyntheticTestProfiles: Boolean,
    ): ModelManifest {
        val requiredExtractionBytes = Math.addExact(
            inspection.unpackedBytes,
            MIN_FREE_SPACE_RESERVE_BYTES,
        )
        ensureStorage(requiredExtractionBytes)
        val entries = extract(archive, staging, inspection.unpackedBytes, isCancelled)
        val manifestFile = entries["manifest.json"] ?: error("Bundle has no manifest")
        val manifest = ModelManifest.parse(manifestFile.readBytes())
        require(manifest.profileHash == inspection.manifest.profileHash) {
            "Model manifest changed during extraction"
        }
        if (!allowSyntheticTestProfiles || !BuildConfig.DEBUG) {
            StandardOpenClipIdentity.requireApproved(manifest)
        }
        manifest.digests.forEach { (name, expected) ->
            val artifact = entries[name] ?: error("Bundle is missing $name")
            require(sha256(artifact, isCancelled) == expected) { "Artifact hash mismatch: $name" }
        }
        return manifest
    }

    private data class ArchiveInspection(
        val manifest: ModelManifest,
        val unpackedBytes: Long,
    )

    private fun inspectArchive(archive: File, isCancelled: () -> Boolean): ArchiveInspection {
        val names = mutableSetOf<String>()
        var total = 0L
        var manifestBytes: ByteArray? = null
        ZipInputStream(FileInputStream(archive)).use { zip ->
            while (true) {
                checkNotCancelled(isCancelled)
                val entry = zip.nextEntry ?: break
                require(!entry.isDirectory && entry.name in ARTIFACT_NAMES && names.add(entry.name)) {
                    "Bundle contains an unexpected or duplicate file"
                }
                var entryBytes = 0L
                val manifest = if (entry.name == "manifest.json") ByteArrayOutputStream() else null
                val buffer = ByteArray(32 * 1024)
                while (true) {
                    checkNotCancelled(isCancelled)
                    val read = zip.read(buffer)
                    if (read < 0) break
                    entryBytes += read
                    total += read
                    require(entryBytes <= MAX_ARTIFACT_BYTES && total <= MAX_UNPACKED_BYTES)
                    if (manifest != null) {
                        require(entryBytes <= ModelManifest.MAX_MANIFEST_BYTES) {
                            "Model manifest exceeds the size limit"
                        }
                        manifest.write(buffer, 0, read)
                    }
                }
                if (manifest != null) manifestBytes = manifest.toByteArray()
                zip.closeEntry()
            }
        }
        require(names == ARTIFACT_NAMES) { "Bundle contents do not match the supported profile" }
        return ArchiveInspection(
            ModelManifest.parse(manifestBytes ?: error("Bundle has no manifest")),
            total,
        )
    }

    private fun writeActivePointer(modelId: String) {
        val activeFile = File(modelsDirectory, "active-model")
        val temporaryPointer = File(modelsDirectory, ".active-${System.nanoTime()}")
        try {
            temporaryPointer.writeText(modelId, Charsets.US_ASCII)
            try {
                Files.move(
                    temporaryPointer.toPath(),
                    activeFile.toPath(),
                    StandardCopyOption.ATOMIC_MOVE,
                    StandardCopyOption.REPLACE_EXISTING,
                )
            } catch (_: AtomicMoveNotSupportedException) {
                Files.move(
                    temporaryPointer.toPath(),
                    activeFile.toPath(),
                    StandardCopyOption.REPLACE_EXISTING,
                )
            }
        } catch (failure: Exception) {
            temporaryPointer.delete()
            throw failure
        }
    }

    private fun extract(
        archive: File,
        destination: File,
        expectedUnpackedBytes: Long,
        isCancelled: () -> Boolean,
    ): Map<String, File> {
        val files = mutableMapOf<String, File>()
        var total = 0L
        ZipInputStream(FileInputStream(archive)).use { zip ->
            while (true) {
                checkNotCancelled(isCancelled)
                val entry = zip.nextEntry ?: break
                val name = entry.name
                require(!entry.isDirectory && name in ARTIFACT_NAMES && name !in files) {
                    "Bundle contains an unexpected or duplicate file"
                }
                val target = File(destination, name)
                var count = 0L
                val output = try {
                    FileOutputStream(target)
                } catch (failure: IOException) {
                    throw privateStorageFailure(failure)
                }
                output.use {
                    val buffer = ByteArray(32 * 1024)
                    while (true) {
                        checkNotCancelled(isCancelled)
                        val read = zip.read(buffer)
                        if (read < 0) break
                        count += read
                        total += read
                        require(count <= MAX_ARTIFACT_BYTES && total <= MAX_UNPACKED_BYTES) {
                            "Model bundle exceeds size limits"
                        }
                        val remainingAfterWrite = expectedUnpackedBytes - total
                        require(remainingAfterWrite >= 0) { "Model bundle size changed during extraction" }
                        ensureStorage(
                            Math.addExact(
                                Math.addExact(read.toLong(), remainingAfterWrite),
                                MIN_FREE_SPACE_RESERVE_BYTES,
                            ),
                        )
                        if (name == "manifest.json") {
                            require(count <= ModelManifest.MAX_MANIFEST_BYTES) {
                                "Model manifest exceeds the size limit"
                            }
                        }
                        try {
                            output.write(buffer, 0, read)
                        } catch (failure: IOException) {
                            throw privateStorageFailure(failure)
                        }
                    }
                    output.fd.sync()
                }
                files[name] = target
                zip.closeEntry()
            }
        }
        require(total == expectedUnpackedBytes) { "Model bundle size changed during extraction" }
        require(files.keys == ARTIFACT_NAMES) { "Bundle contents do not match the supported profile" }
        return files
    }

    private fun ensureStorage(requiredBytes: Long) {
        if (requiredBytes < 0 || usableSpaceBytes(modelsDirectory) < requiredBytes) {
            throw IOException(
                "Not enough private storage for model setup; free space the required amount and retry",
            )
        }
    }

    private fun validateSessions(
        manifest: ModelManifest,
        root: File,
        isCancelled: () -> Boolean = { false },
    ) {
        checkNotCancelled(isCancelled)
        val environment = OrtEnvironment.getEnvironment()
        val options = OrtSession.SessionOptions().apply {
            setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
            setInterOpNumThreads(1)
            setIntraOpNumThreads(1)
        }
        try {
            environment.createSession(File(root, "image.onnx").path, options).use { session ->
                checkNotCancelled(isCancelled)
                require(session.inputInfo.keys == setOf(manifest.imageInput))
                require(manifest.imageOutput in session.outputInfo)
                validateTensor(session.getInputInfo(), manifest.imageInput, OnnxJavaType.FLOAT, manifest.imageShape)
                validateTensor(session.getOutputInfo(), manifest.imageOutput, OnnxJavaType.FLOAT,
                    longArrayOf(1, manifest.embeddingDimensions.toLong()))
            }
            environment.createSession(File(root, "text.onnx").path, options).use { session ->
                checkNotCancelled(isCancelled)
                require(session.inputInfo.keys == setOf(manifest.textInput))
                require(manifest.textOutput in session.outputInfo)
                validateTensor(session.getInputInfo(), manifest.textInput, OnnxJavaType.INT64, manifest.textShape)
                validateTensor(session.getOutputInfo(), manifest.textOutput, OnnxJavaType.FLOAT,
                    longArrayOf(1, manifest.embeddingDimensions.toLong()))
            }
        } finally {
            options.close()
        }
        ClipBpeTokenizer(
            File(root, "vocab.json").readBytes(),
            File(root, "merges.txt").readBytes(),
            manifest,
        )
        OnnxClipEncoder(InstalledModel(root, manifest)).use { encoder ->
            checkNotCancelled(isCancelled)
            val elements = manifest.imageShape.fold(1L) { product, size ->
                Math.multiplyExact(product, size)
            }.toInt()
            val pixels = manifest.inputSize * manifest.inputSize
            val probe = FloatArray(elements)
            for (channel in 0..2) {
                val value = (128 / 255f - manifest.mean[channel]) / manifest.std[channel]
                for (index in 0 until pixels) probe[channel * pixels + index] = value
            }
            encoder.encodeImageTensor(probe)
            checkNotCancelled(isCancelled)
            encoder.encodeText("a")
        }
    }

    private fun checkNotCancelled(isCancelled: () -> Boolean) {
        if (isCancelled() || Thread.currentThread().isInterrupted) {
            throw CancellationException("Modelimport abgebrochen")
        }
    }

    private fun validateTensor(
        info: Map<String, NodeInfo>,
        name: String,
        type: OnnxJavaType,
        shape: LongArray,
    ) {
        val tensor = info[name]?.info as? TensorInfo ?: error("ONNX tensor '$name' was not found")
        require(tensor.type == type && tensor.shape.contentEquals(shape)) {
            "ONNX tensor '$name' does not match the profile"
        }
    }

    private fun copyBounded(
        input: InputStream,
        output: File,
        max: Long,
        isCancelled: () -> Boolean,
    ) {
        val sink = try {
            output.outputStream()
        } catch (failure: IOException) {
            throw privateStorageFailure(failure)
        }
        sink.use {
            val buffer = ByteArray(64 * 1024)
            var total = 0L
            while (true) {
                if (isCancelled() || Thread.currentThread().isInterrupted) {
                    throw CancellationException("Modelimport abgebrochen")
                }
                val read = input.read(buffer)
                if (read < 0) break
                total += read
                require(total <= max) { "Model archive exceeds the size limit" }
                ensureStorage(Math.addExact(read.toLong(), MIN_FREE_SPACE_RESERVE_BYTES))
                try {
                    sink.write(buffer, 0, read)
                } catch (failure: IOException) {
                    throw privateStorageFailure(failure)
                }
            }
        }
    }

    companion object {
        private const val MAX_ARCHIVE_BYTES = 1024L * 1024 * 1024
        private const val MAX_ARTIFACT_BYTES = 512L * 1024 * 1024
        private const val MAX_UNPACKED_BYTES = 1025L * 1024 * 1024
        private const val MIN_FREE_SPACE_RESERVE_BYTES = 16L * 1024 * 1024
        private val ARTIFACT_NAMES = setOf("manifest.json", "image.onnx", "text.onnx", "vocab.json", "merges.txt")

        private fun sha256(
            file: File,
            isCancelled: () -> Boolean = { false },
        ): String {
            require(file.isFile)
            val digest = MessageDigest.getInstance("SHA-256")
            file.inputStream().buffered().use { input ->
                val buffer = ByteArray(64 * 1024)
                while (true) {
                    if (isCancelled() || Thread.currentThread().isInterrupted) {
                        throw CancellationException("Modelimport abgebrochen")
                    }
                    val read = input.read(buffer)
                    if (read < 0) break
                    digest.update(buffer, 0, read)
                }
            }
            return digest.digest().joinToString("") { "%02x".format(it.toInt() and 0xff) }
        }

        private fun sha256(bytes: ByteArray): String =
            MessageDigest.getInstance("SHA-256").digest(bytes)
                .joinToString("") { "%02x".format(it.toInt() and 0xff) }
    }
}
