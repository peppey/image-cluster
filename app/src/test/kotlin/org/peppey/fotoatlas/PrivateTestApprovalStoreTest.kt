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

    @Test
    fun commitsOnlyOneGenerationAfterSignedExtractionAndGraphValidation() {
        val directory = newTempDirectory()
        try {
            val bundle = syntheticBundle()
            val signed = signedApproval(bundle)
            var graphCalls = 0
            val store = store(directory, graphValidation = { manifest, root, _ ->
                graphCalls++
                assertFalse(File(directory, "active-approval").exists())
                assertFalse(File(directory, "active-model").exists())
                assertEquals(manifest.profileHash, ModelManifest.parse(File(root, "manifest.json").readBytes()).profileHash)
                manifest.digests.forEach { (name, expected) ->
                    assertEquals(expected, sha256(File(root, name).readBytes()))
                }
            })
            assertTrue(store.install(ByteArrayInputStream(bundle), signed.first, signed.second))
            assertEquals(1, graphCalls)
            val active = activeDirectory(directory)
            assertTrue(File(active, "model/image.onnx").isFile)
            assertTrue(File(active, "model.zip").readBytes().contentEquals(bundle))
            assertEquals(setOf("active-approval", active.name), directory.list()?.toSet())
            assertFalse(File(directory, "active-model").exists())
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun graphFailureCancellationIoFailureAndChangedFilesPreservePreviousGeneration() {
        val directory = newTempDirectory()
        try {
            val original = syntheticBundle()
            val signed = signedApproval(original)
            assertTrue(store(directory).install(ByteArrayInputStream(original), signed.first, signed.second))
            val before = activeDirectory(directory)
            val manifest = JSONObject(manifestBytes().toString(Charsets.UTF_8))
                .put("version", "replacement").toString().toByteArray(Charsets.UTF_8)
            val replacement = syntheticBundle(manifest)
            val nextSignature = signedApproval(replacement, manifestBytes = manifest)
            fun unchanged() {
                assertEquals(before, activeDirectory(directory))
                assertEquals(setOf("active-approval", before.name), directory.list()?.toSet())
                assertTrue(File(before, "model.zip").readBytes().contentEquals(original))
                assertTrue(File(before, "model/manifest.json").readBytes().contentEquals(manifestBytes()))
            }
            var graphCalls = 0
            val failedGraph = store(directory, graphValidation = { _, _, _ ->
                graphCalls++
                throw IllegalArgumentException("synthetic graph rejection")
            })
            assertFalse(failedGraph.install(ByteArrayInputStream(replacement), nextSignature.first, nextSignature.second))
            assertEquals(1, graphCalls)
            unchanged()

            var cancelled = false
            val cancelledGraph = store(directory, graphValidation = { _, _, _ -> cancelled = true })
            assertFalse(cancelledGraph.install(ByteArrayInputStream(replacement), nextSignature.first, nextSignature.second) { cancelled })
            unchanged()

            val brokenStream = object : ByteArrayInputStream(replacement) {
                override fun close() { throw java.io.IOException("synthetic close failure") }
            }
            assertFalse(store(directory).install(brokenStream, nextSignature.first, nextSignature.second))
            unchanged()

            val tampered = store(directory, graphValidation = { _, root, _ -> File(root, "image.onnx").writeText("changed") })
            assertFalse(tampered.install(ByteArrayInputStream(replacement), nextSignature.first, nextSignature.second))
            unchanged()

            val insufficientSpace = store(directory, usableSpaceBytes = { 0L })
            assertFalse(insufficientSpace.install(ByteArrayInputStream(replacement), nextSignature.first, nextSignature.second))
            unchanged()

            var extractionExhausted = false
            val extractionFailure = store(directory, usableSpaceBytes = { root ->
                if (root.listFiles().orEmpty().any { it.name.startsWith(".approval-") &&
                        File(it, "model/image.onnx").exists()
                    }
                ) {
                    extractionExhausted = true
                    0L
                } else Long.MAX_VALUE
            })
            assertFalse(extractionFailure.install(ByteArrayInputStream(replacement), nextSignature.first, nextSignature.second))
            assertTrue(extractionExhausted)
            unchanged()

            val originalNow = now
            val expiredDuringGraph = store(directory, graphValidation = { _, _, _ -> now = 1767225700L })
            assertFalse(expiredDuringGraph.install(ByteArrayInputStream(replacement), nextSignature.first, nextSignature.second))
            now = originalNow
            unchanged()

            val valid = store(directory, graphValidation = { _, _, _ ->
                assertEquals(before, activeDirectory(directory))
                assertTrue(File(before, "model.zip").readBytes().contentEquals(original))
            })
            assertTrue(valid.install(ByteArrayInputStream(replacement), nextSignature.first, nextSignature.second))
            val after = activeDirectory(directory)
            assertTrue(after != before)
            assertEquals(setOf("active-approval", after.name), directory.list()?.toSet())
            assertTrue(File(after, "model/manifest.json").readBytes().contentEquals(manifest))
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun invalidApprovalNeverReachesGraphAndCorruptInstalledModelNeverReachesReloadCallback() {
        val directory = newTempDirectory()
        try {
            val bundle = syntheticBundle()
            val signed = signedApproval(bundle)
            var graphCalls = 0
            val store = store(directory, graphValidation = { _, _, _ -> graphCalls++ })
            assertFalse(store.install(ByteArrayInputStream(bundle), signed.first, signed.second.copyOf().apply { this[0] = (this[0].toInt() xor 1).toByte() }))
            assertEquals(0, graphCalls)
            assertTrue(directory.listFiles().orEmpty().isEmpty())
            assertTrue(store.install(ByteArrayInputStream(bundle), signed.first, signed.second))
            assertEquals(1, graphCalls)
            File(activeDirectory(directory), "model/manifest.json").appendText(" ")
            var reloadCalls = 0
            assertNull(store.useVerifiedArchive { reloadCalls++; true })
            assertEquals(0, reloadCalls)
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun signedReloadChecksNewStoreBeforeGraphAndConsumerWithoutLegacyPointer() {
        val directory = newTempDirectory()
        try {
            val bundle = syntheticBundle()
            val signed = signedApproval(bundle)
            assertTrue(store(directory).install(ByteArrayInputStream(bundle), signed.first, signed.second))
            val active = activeDirectory(directory)
            val calls = mutableListOf<String>()
            val reloaded = store(directory, graphValidation = { model, root, _ ->
                assertEquals(File(active, "model"), root)
                assertEquals("test-1", model.version)
                calls += "graph"
            }).useVerifiedModel { model ->
                assertEquals(File(active, "model"), model.root)
                assertEquals("test-1", model.manifest.version)
                calls += "consumer"
                model.manifest.profileHash
            }
            assertNotNull(reloaded)
            assertEquals(listOf("graph", "consumer"), calls)
            assertEquals(active, activeDirectory(directory))
            assertFalse(File(directory, "active-model").exists())
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun signedReloadRejectsTamperedComponentsBeforeGraphOrConsumer() {
        val directory = newTempDirectory()
        try {
            val bundle = syntheticBundle()
            val signed = signedApproval(bundle)
            assertTrue(store(directory).install(ByteArrayInputStream(bundle), signed.first, signed.second))
            val generation = activeDirectory(directory)
            val files = listOf(
                "approval.payload", "approval.signature", "model.zip", "last-observed-time",
                "model/manifest.json", "model/image.onnx", "model/text.onnx", "model/vocab.json", "model/merges.txt",
            )
            var graphCalls = 0
            val validation = store(directory, graphValidation = { _, _, _ -> graphCalls++ })
            files.forEach { path ->
                val file = File(generation, path)
                val original = file.readBytes()
                try {
                    file.writeBytes(original + byteArrayOf(1))
                    var consumerCalls = 0
                    assertNull(path, validation.useVerifiedModel { consumerCalls++; true })
                    assertEquals(path, 0, consumerCalls)
                    assertEquals(generation, activeDirectory(directory))
                } finally {
                    file.writeBytes(original)
                }
            }
            assertNull(store(directory, key = null, graphValidation = { _, _, _ -> error("No trust") }).useVerifiedModel { true })
            assertNull(store(directory, appId = "org.peppey.fotoatlas", graphValidation = { _, _, _ -> error("Wrong app") }).useVerifiedModel { true })
            now += 20
            assertTrue(store(directory).useVerifiedModel { true } == true)
            now -= 1
            assertNull(validation.useVerifiedModel { true })
            now = 1767225700L
            assertNull(validation.useVerifiedModel { true })
            assertEquals(0, graphCalls)
        } finally {
            directory.deleteRecursively()
            now = 1767225600L
        }
    }

    @Test
    fun reloadProbeFailureCancellationExpiryAndMutationCannotReachConsumer() {
        val directory = newTempDirectory()
        try {
            val bundle = syntheticBundle()
            val signed = signedApproval(bundle)
            assertTrue(store(directory).install(ByteArrayInputStream(bundle), signed.first, signed.second))
            val generation = activeDirectory(directory)
            var consumerCalls = 0
            assertNull(store(directory, graphValidation = { _, _, _ -> error("synthetic graph rejection") })
                .useVerifiedModel { consumerCalls++; true })
            var cancelled = false
            assertNull(store(directory, graphValidation = { _, _, _ -> cancelled = true })
                .useVerifiedModel(isCancelled = { cancelled }) { consumerCalls++; true })
            assertNull(store(directory, graphValidation = { _, _, _ -> now = 1767225700L })
                .useVerifiedModel { consumerCalls++; true })
            now = 1767225600L
            val image = File(generation, "model/image.onnx")
            val saved = image.readBytes()
            assertNull(store(directory, graphValidation = { _, root, _ -> File(root, "image.onnx").appendText("changed") })
                .useVerifiedModel { consumerCalls++; true })
            image.writeBytes(saved)
            assertEquals(0, consumerCalls)
            assertEquals(generation, activeDirectory(directory))
            assertTrue(store(directory).useVerifiedModel { true } == true)
        } finally {
            directory.deleteRecursively()
            now = 1767225600L
        }
    }

    @Test
    fun realApplicationModelEntryRemainsClosedEvenWithStoredSignedAndLegacyPointers() {
        val directory = newTempDirectory()
        try {
            val bundle = syntheticBundle()
            val signed = signedApproval(bundle)
            assertTrue(store(directory).install(ByteArrayInputStream(bundle), signed.first, signed.second))
            val generation = activeDirectory(directory)
            val priorClock = File(generation, "last-observed-time").readBytes()
            val legacyId = ModelManifest.parse(manifestBytes()).profileHash
            val legacy = File(directory, legacyId).apply { mkdir() }
            File(legacy, "manifest.json").writeBytes(manifestBytes())
            File(directory, "active-model").writeText(legacyId)
            assertFalse(BuildConfig.REAL_MODEL_PROVISIONING_ENABLED)
            var consumerCalls = 0
            val importer = ModelBundleImporter(directory)
            assertNull(importer.useApplicationModel(BuildConfig.APPLICATION_ID) { consumerCalls++; true })
            assertNull(importer.useApplicationModel("org.peppey.fotoatlas.privatetest") { consumerCalls++; true })
            assertEquals(0, consumerCalls)
            assertEquals(generation, activeDirectory(directory))
            assertEquals(legacyId, File(directory, "active-model").readText())
            assertTrue(File(generation, "last-observed-time").readBytes().contentEquals(priorClock))
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun separateBoundedInputsCommitOnlyAfterActualSignedArchiveAndGraphChecks() {
        val directory = newTempDirectory()
        try {
            val bundle = syntheticBundle()
            val signed = signedApproval(bundle)
            val events = mutableListOf<String>()
            fun input(label: String, bytes: ByteArray): ByteArrayInputStream {
                events += "open:$label"
                return object : ByteArrayInputStream(bytes) {
                    override fun close() { events += "close:$label" }
                }
            }
            val store = store(directory, graphValidation = { _, _, _ ->
                assertFalse(File(directory, "active-approval").exists())
                events += "graph"
            })
            assertTrue(store.installFromInputs(
                openArchive = { input("archive", bundle) },
                openDescriptor = { input("descriptor", signed.first) },
                openSignature = { input("signature", signed.second) },
            ))
            assertEquals(listOf("open:descriptor", "close:descriptor", "open:signature", "close:signature",
                "open:archive", "graph", "close:archive"), events)
            val generation = activeDirectory(directory)
            assertTrue(File(generation, "approval.payload").readBytes().contentEquals(signed.first))
            assertTrue(File(generation, "approval.signature").readBytes().contentEquals(signed.second))
            assertTrue(File(generation, "model.zip").readBytes().contentEquals(bundle))
            assertFalse(File(directory, "active-model").exists())
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun invalidApprovalStreamsAndCancellationLeavePreviousGenerationAndDoNotOpenArchive() {
        val directory = newTempDirectory()
        try {
            val bundle = syntheticBundle()
            val signed = signedApproval(bundle)
            assertTrue(store(directory).install(ByteArrayInputStream(bundle), signed.first, signed.second))
            val generation = activeDirectory(directory)
            var archiveOpens = 0
            var signatureOpens = 0
            var graphCalls = 0
            val store = store(directory, graphValidation = { _, _, _ -> graphCalls++ })
            fun attempt(descriptor: ByteArray, signature: ByteArray, cancelled: () -> Boolean = { false }): Boolean =
                store.installFromInputs(
                    openArchive = { archiveOpens++; ByteArrayInputStream(bundle) },
                    openDescriptor = { ByteArrayInputStream(descriptor) },
                    openSignature = { signatureOpens++; ByteArrayInputStream(signature) },
                    isCancelled = cancelled,
                )
            assertFalse(attempt(ByteArray(2049), signed.second))
            assertFalse(attempt(ByteArray(0), signed.second))
            assertEquals(0, signatureOpens)
            assertFalse(attempt(signed.first, ByteArray(513)))
            assertFalse(attempt(signed.first, ByteArray(255)))
            assertFalse(attempt(signed.first, signed.second) { true })
            assertFalse(store.installFromInputs(
                openArchive = { archiveOpens++; ByteArrayInputStream(bundle) },
                openDescriptor = {
                    object : ByteArrayInputStream(signed.first) {
                        override fun close() { throw java.io.IOException("synthetic provider failure") }
                    }
                },
                openSignature = { signatureOpens++; ByteArrayInputStream(signed.second) },
            ))
            assertEquals(2, signatureOpens)
            assertEquals(0, archiveOpens)
            assertEquals(0, graphCalls)
            assertEquals(generation, activeDirectory(directory))
            assertTrue(File(generation, "model.zip").readBytes().contentEquals(bundle))
            assertEquals(setOf("active-approval", generation.name), directory.list()?.toSet())
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun appSetupGateDeniesAllProviderAccessAndCannotFallBackToUnsignedImport() {
        val directory = newTempDirectory()
        try {
            val bundle = syntheticBundle()
            val signed = signedApproval(bundle)
            assertTrue(store(directory).install(ByteArrayInputStream(bundle), signed.first, signed.second))
            val generation = activeDirectory(directory)
            assertFalse(BuildConfig.REAL_MODEL_PROVISIONING_ENABLED)
            val importer = ModelBundleImporter(directory)
            var providersOpened = 0
            listOf(BuildConfig.APPLICATION_ID, PRIVATE_APP_ID, "org.peppey.fotoatlas", "unrelated.app").forEach { appId ->
                assertFalse(importer.isApplicationModelSetupAvailable(appId))
                assertFalse(importer.installApplicationModel(
                    appId,
                    openArchive = { providersOpened++; ByteArrayInputStream(bundle) },
                    openDescriptor = { providersOpened++; ByteArrayInputStream(signed.first) },
                    openSignature = { providersOpened++; ByteArrayInputStream(signed.second) },
                ))
                assertNull(importer.useApplicationModel(appId) { error("No model authority configured") })
            }
            val noAuthority = store(directory, key = null)
            assertFalse(noAuthority.installFromInputs(
                openArchive = { providersOpened++; ByteArrayInputStream(bundle) },
                openDescriptor = { providersOpened++; ByteArrayInputStream(signed.first) },
                openSignature = { providersOpened++; ByteArrayInputStream(signed.second) },
            ))
            assertEquals(0, providersOpened)
            assertFalse(File(directory, "active-model").exists())
            assertEquals(generation, activeDirectory(directory))
            assertTrue(File(generation, "model.zip").readBytes().contentEquals(bundle))
        } finally {
            directory.deleteRecursively()
        }
    }

    private fun store(
        directory: File,
        key: ByteArray? = authority.public.encoded,
        appId: String = PRIVATE_APP_ID,
        usableSpaceBytes: (File) -> Long = { it.usableSpace },
        graphValidation: (ModelManifest, File, () -> Boolean) -> Unit = { _, _, _ -> },
    ) = PrivateTestApprovalStore(
            directory,
            key,
            appId,
            nowEpochSeconds = { now },
            usableSpaceBytes = usableSpaceBytes,
            testGraphValidation = graphValidation,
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
