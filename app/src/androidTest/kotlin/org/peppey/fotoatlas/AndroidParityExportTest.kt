package org.peppey.fotoatlas

import android.graphics.Bitmap
import android.os.Build
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.security.MessageDigest
import java.util.Base64

@RunWith(AndroidJUnit4::class)
class AndroidParityExportTest {
    @Test
    fun testExportEvidence() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val arguments = InstrumentationRegistry.getArguments()
        val expectedBundleSha256 = arguments.getString("bundle_sha256")
            ?: error("bundle_sha256 is required")
        val expectedCheckpointSha256 = arguments.getString("checkpoint_sha256")
            ?: error("checkpoint_sha256 is required")
        val provenanceUrl = arguments.getString("provenance_url")
            ?: error("provenance_url is required")
        val licenseExpression = arguments.getString("license_expression")
            ?: error("license_expression is required")
        check(arguments.getString("license_reviewed") == "true")
        check(arguments.getString("execute_graphs") == "true")

        val filesDirectory = instrumentation.targetContext.filesDir
        val parityDirectory = File(filesDirectory, "parity")
        check(!java.nio.file.Files.isSymbolicLink(parityDirectory.toPath()))
        checkPrivateChild(filesDirectory, parityDirectory)
        check(parityDirectory.isDirectory)
        val bundle = File(parityDirectory, "bundle.zip")
        val inputsFile = File(parityDirectory, "inputs.json")
        check(!java.nio.file.Files.isSymbolicLink(bundle.toPath()))
        check(!java.nio.file.Files.isSymbolicLink(inputsFile.toPath()))
        check(bundle.isFile && bundle.length() <= 1024L * 1024 * 1024)
        check(inputsFile.isFile && inputsFile.length() <= 32L * 1024 * 1024)
        val inputs = JSONObject(inputsFile.readText())
        check(inputs.getString("schema") == "fotoatlas.model-parity-inputs.v1")
        check(inputs.getString("contract_sha256") == CONTRACT_SHA256)
        check(inputs.getString("fixture_sha256") == inputsSha256(inputs))

        val scratchDirectory = java.nio.file.Files
            .createTempDirectory(parityDirectory.toPath(), "android-parity-")
            .toFile()
        try {
            checkPrivateChild(parityDirectory, scratchDirectory)
            val modelDirectory = File(scratchDirectory, "model")
            check(modelDirectory.mkdir())
            checkPrivateChild(scratchDirectory, modelDirectory)
            val installed = bundle.inputStream().use { input ->
                ModelBundleImporter(modelDirectory).import(
                    input,
                    expectedBundleSha256,
                    allowSyntheticTestProfiles = true,
                )
            }
            val manifest = installed.manifest
            check(manifest.checkpointSha256 == expectedCheckpointSha256)
            check(manifest.sourceUrl == provenanceUrl)
            check(manifest.licenseExpression == licenseExpression)
            check(manifest.modelId == "open_clip:ViT-B-32:laion2b_s34b_b79k")

            OnnxClipEncoder(installed).use { encoder ->
                val direct = inputs.getJSONObject("direct_inputs")
                val channels = direct.getJSONArray("image_channels").toFloatArray()
                val planeSize = manifest.inputSize * manifest.inputSize
                val directImage = FloatArray(3 * planeSize) { index ->
                    channels[index / planeSize]
                }
                val directTokens = direct.getJSONArray("token_ids").toLongArray()

                val directImageEmbeddings = JSONObject().put(
                    "direct_image",
                    encoder.encodeImageTensor(directImage).toJson(),
                )
                val directTextEmbeddings = JSONObject().put(
                    "direct_text",
                    encoder.encodeTextTokens(directTokens).toJson(),
                )
                val productionTensors = JSONObject()
                val productionImageEmbeddings = JSONObject()
                val imageCases = inputs.getJSONArray("images")
                check(imageCases.length() in 1..16)
                for (index in 0 until imageCases.length()) {
                    val imageCase = imageCases.getJSONObject(index)
                    val id = imageCase.getString("id")
                    require(id.matches(Regex("[a-z0-9_]{1,64}")))
                    val format = imageCase.getString("format")
                    require(format in IMAGE_FORMATS)
                    val bytes = Base64.getDecoder().decode(imageCase.getString("base64"))
                    require(bytes.size <= 2 * 1024 * 1024)
                    val imageFile = java.nio.file.Files
                        .createTempFile(scratchDirectory.toPath(), "$id-", ".$format")
                        .toFile()
                    checkPrivateChild(scratchDirectory, imageFile)
                    try {
                        imageFile.writeBytes(bytes)
                        val bitmap = requireNotNull(
                            PhotoBitmapDecoder.decode(imageFile, manifest.inputSize),
                        )
                        try {
                            val tensor = encoder.preprocessImage(bitmap)
                            productionTensors.put(id, tensor.toJson())
                            productionImageEmbeddings.put(
                                id,
                                encoder.encodeImageTensor(tensor).toJson(),
                            )
                        } finally {
                            bitmap.recycle()
                        }
                    } finally {
                        imageFile.delete()
                    }
                }

                val tokenIds = JSONObject()
                val productionTextEmbeddings = JSONObject()
                val textCases = inputs.getJSONArray("texts")
                check(textCases.length() in 1..32)
                for (index in 0 until textCases.length()) {
                    val textCase = textCases.getJSONObject(index)
                    val id = textCase.getString("id")
                    require(id.matches(Regex("[a-z0-9_]{1,64}")))
                    val text = textCase.getString("text")
                    val encoded = runCatching { encoder.tokenize(text) }.getOrNull()
                    val embedding = runCatching { encoder.encodeText(text) }.getOrNull()
                    if (encoded == null || embedding == null) {
                        tokenIds.put(id, JSONObject().put("status", "rejected"))
                    } else {
                        tokenIds.put(
                            id,
                            JSONObject()
                                .put("status", "encoded")
                                .put("tokens", encoded.toJson()),
                        )
                        productionTextEmbeddings.put(id, embedding.toJson())
                    }
                }

                val output = JSONObject()
                    .put("schema", "fotoatlas.model-parity-evidence.v1")
                    .put("runtime_kind", "android-device")
                    .put("runtime", "onnxruntime-android-1.20.0")
                    .put("android_api", Build.VERSION.SDK_INT)
                    .put("contract_sha256", inputs.getString("contract_sha256"))
                    .put("fixture_sha256", inputs.getString("fixture_sha256"))
                    .put("checkpoint_sha256", expectedCheckpointSha256)
                    .put("bundle_sha256", expectedBundleSha256)
                    .put("manifest_sha256", sha256(bundleManifestBytes(bundle)))
                    .put("android_profile_hash", manifest.profileHash)
                    .put("provenance_sha256", sha256(provenanceUrl.toByteArray(Charsets.UTF_8)))
                    .put("license_expression", licenseExpression)
                    .put("license_reviewed", true)
                    .put(
                        "direct_inputs",
                        JSONObject()
                            .put("image_shape", direct.getJSONArray("image_shape"))
                            .put("image_channels", direct.getJSONArray("image_channels"))
                            .put("token_shape", direct.getJSONArray("token_shape"))
                            .put("token_ids", direct.getJSONArray("token_ids")),
                    )
                    .put(
                        "production_inputs",
                        JSONObject()
                            .put("image_tensors", productionTensors)
                            .put("token_ids", tokenIds),
                    )
                    .put(
                        "direct",
                        JSONObject()
                            .put("image_embeddings", directImageEmbeddings)
                            .put("text_embeddings", directTextEmbeddings),
                    )
                    .put(
                        "production",
                        JSONObject()
                            .put("image_embeddings", productionImageEmbeddings)
                            .put("text_embeddings", productionTextEmbeddings),
                    )
                val outputFile = File(parityDirectory, "android-evidence.json")
                check(!java.nio.file.Files.isSymbolicLink(outputFile.toPath()))
                outputFile.delete()
                check(outputFile.createNewFile())
                outputFile.writeText(output.toString())
            }
        } finally {
            deleteTreeSafely(scratchDirectory)
        }
    }

    private fun checkPrivateChild(parent: File, child: File) {
        check(!java.nio.file.Files.isSymbolicLink(child.toPath()))
        check(child.canonicalFile.parentFile == parent.canonicalFile)
    }

    private fun deleteTreeSafely(directory: File) {
        if (!java.nio.file.Files.exists(
                directory.toPath(),
                java.nio.file.LinkOption.NOFOLLOW_LINKS,
            )
        ) return
        java.nio.file.Files.walkFileTree(
            directory.toPath(),
            object : java.nio.file.SimpleFileVisitor<java.nio.file.Path>() {
                override fun visitFile(
                    file: java.nio.file.Path,
                    attributes: java.nio.file.attribute.BasicFileAttributes,
                ): java.nio.file.FileVisitResult {
                    java.nio.file.Files.deleteIfExists(file)
                    return java.nio.file.FileVisitResult.CONTINUE
                }

                override fun postVisitDirectory(
                    dir: java.nio.file.Path,
                    error: java.io.IOException?,
                ): java.nio.file.FileVisitResult {
                    if (error != null) throw error
                    java.nio.file.Files.deleteIfExists(dir)
                    return java.nio.file.FileVisitResult.CONTINUE
                }
            },
        )
    }

    private fun bundleManifestBytes(bundle: File): ByteArray =
        java.util.zip.ZipFile(bundle).use { zip ->
            zip.getInputStream(zip.getEntry("manifest.json")).use { it.readBytes() }
        }

    private fun sha256(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes)
            .joinToString("") { "%02x".format(it.toInt() and 0xff) }

    private fun inputsSha256(inputs: JSONObject): String {
        val digest = MessageDigest.getInstance("SHA-256")
        fun addText(value: String) {
            val bytes = value.toByteArray(Charsets.UTF_8)
            digest.update(java.nio.ByteBuffer.allocate(8).putLong(bytes.size.toLong()).array())
            digest.update(bytes)
        }
        fun JSONObject.arrayOf(name: String): JSONArray = getJSONArray(name)
        addText(inputs.getString("schema"))
        addText(inputs.getString("contract_sha256"))
        val expectedImages = listOf(
            "landscape_odd", "portrait_odd", "large_landscape", "alpha_png",
            "grayscale_png", "exif_rotate_90", "exif_rotate_270",
        )
        val images = inputs.arrayOf("images")
        check(images.length() == expectedImages.size)
        for (index in expectedImages.indices) {
            val image = images.getJSONObject(index)
            check(image.getString("id") == expectedImages[index])
            addText(image.getString("id"))
            addText(image.getString("format"))
            digest.update(
                java.nio.ByteBuffer.allocate(12)
                    .putInt(image.getInt("width"))
                    .putInt(image.getInt("height"))
                    .putInt(image.getInt("orientation"))
                    .array(),
            )
            val bytes = Base64.getDecoder().decode(image.getString("base64"))
            digest.update(java.nio.ByteBuffer.allocate(8).putLong(bytes.size.toLong()).array())
            digest.update(bytes)
        }
        val expectedTexts = listOf(
            "A &amp; B <b>café</b>",
            "Été 中文 — naïve, déjà vu!",
            "  tabs\tand\nmultiple   spaces?! ",
            "parity ".repeat(77),
            "   ",
        )
        val textIds = listOf(
            "html_entities", "unicode_punctuation", "whitespace",
            "context_boundary", "blank_invalid",
        )
        val texts = inputs.arrayOf("texts")
        check(texts.length() == expectedTexts.size)
        for (index in expectedTexts.indices) {
            val textCase = texts.getJSONObject(index)
            check(textCase.getString("id") == textIds[index])
            check(textCase.getString("text") == expectedTexts[index])
            addText(textCase.getString("id"))
            addText(textCase.getString("text"))
        }
        val direct = inputs.getJSONObject("direct_inputs")
        check(direct.getJSONArray("image_shape").toLongArray().contentEquals(longArrayOf(1, 3, 224, 224)))
        check(direct.getJSONArray("image_channels").toFloatArray().contentEquals(floatArrayOf(0.2f, 0.4f, 0.8f)))
        check(direct.getJSONArray("token_shape").toLongArray().contentEquals(longArrayOf(1, 77)))
        check(direct.getJSONArray("token_ids").toLongArray().contentEquals(
            longArrayOf(49406, 320, 1125, 49407) + LongArray(73),
        ))
        addText("direct-inputs.v1")
        return digest.digest().joinToString("") { "%02x".format(it.toInt() and 0xff) }
    }

    private fun JSONArray.toFloatArray(): FloatArray =
        FloatArray(length()) { getDouble(it).toFloat() }

    private fun JSONArray.toLongArray(): LongArray =
        LongArray(length()) { getLong(it) }

    private fun FloatArray.toJson(): JSONArray = JSONArray().also { array ->
        forEach(array::put)
    }

    private fun LongArray.toJson(): JSONArray = JSONArray().also { array ->
        forEach(array::put)
    }

    companion object {
        private const val CONTRACT_SHA256 = "ce0879541d844d2d331572605dcf17e80d164b944024387625b0fffa73227f86"
        private val IMAGE_FORMATS = setOf("jpg", "png")
    }
}
