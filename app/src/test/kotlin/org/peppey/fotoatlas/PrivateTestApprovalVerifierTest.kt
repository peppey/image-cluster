package org.peppey.fotoatlas

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.security.KeyPair
import java.security.KeyPairGenerator
import java.security.Signature

class PrivateTestApprovalVerifierTest {
    private val authority: KeyPair = KeyPairGenerator.getInstance("RSA").apply {
        initialize(2048)
    }.generateKeyPair()
    private val archive = "a".repeat(64)
    private val manifest = "b".repeat(64)
    private val now = 1767225600L

    private fun payload(): String = listOf(
        "version=fotoatlas.private-test-approval.v1",
        "purpose=private-test",
        "application_id=org.peppey.fotoatlas.privatetest",
        "model_id=open_clip:ViT-B-32:laion2b_s34b_b79k",
        "profile=fotoatlas.android-onnx.v1",
        "checkpoint_sha256=ac4f8c4b88af6d963118cbf40ad93176d092abbedfcb752601ae1866352656e6",
        "source_url=https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
        "manifest_sha256=$manifest",
        "archive_sha256=$archive",
        "not_before=1767225500",
        "expires=1767225700",
    ).joinToString("\n", postfix = "\n")

    private fun sign(payload: ByteArray, key: KeyPair = authority): ByteArray =
        Signature.getInstance("SHA256withRSA").run {
            initSign(key.private)
            update(payload)
            sign()
        }

    private fun verify(
        text: String = payload(),
        key: ByteArray? = authority.public.encoded,
        signature: ByteArray = sign(text.toByteArray(Charsets.US_ASCII)),
        appId: String = "org.peppey.fotoatlas.privatetest",
        archiveHash: String = archive,
        manifestHash: String = manifest,
        time: Long? = now,
    ): Boolean = PrivateTestApprovalVerifier.verify(
        text.toByteArray(Charsets.US_ASCII), signature, key, appId, archiveHash, manifestHash, time,
    )

    @Test
    fun validSignedApprovalRequiresPinnedKeyAndExactBytes() {
        assertTrue(verify())
        val alternateSource = payload().replace(
            "b79K\n", "b79K/blob/main/open_clip_model.safetensors\n",
        )
        assertTrue(verify(alternateSource))
        assertFalse(verify(key = null))
        assertFalse(verify(key = byteArrayOf(1, 2, 3)))
        val other = KeyPairGenerator.getInstance("RSA").apply { initialize(2048) }.generateKeyPair()
        assertFalse(verify(key = other.public.encoded))
        assertFalse(verify(signature = sign("different".toByteArray())))
        assertFalse(verify(signature = byteArrayOf(1)))
        assertFalse(PrivateTestApprovalVerifier.verify(null, null, null, "", "", "", null))
        assertFalse(PrivateTestApprovalVerifier.verify(
            ByteArray(2049), ByteArray(256), authority.public.encoded,
            "org.peppey.fotoatlas.privatetest", archive, manifest, now,
        ))
        val signed = payload().toByteArray(Charsets.US_ASCII)
        assertFalse(verify(text = payload().replace("private-test\n", "private-best\n"), signature = sign(signed)))
    }

    @Test
    fun rejectsSignedWrongIdentityPurposeAndHashes() {
        val modifications = listOf(
            "v1" to "v2",
            "purpose=private-test" to "purpose=production",
            "application_id=org.peppey.fotoatlas.privatetest" to "application_id=org.peppey.fotoatlas",
            "model_id=open_clip" to "model_id=other",
            "profile=fotoatlas.android-onnx.v1" to "profile=other",
            "checkpoint_sha256=ac4f" to "checkpoint_sha256=bc4f",
            "source_url=https://huggingface.co" to "source_url=https://example.com",
            "manifest_sha256=$manifest" to "manifest_sha256=${"c".repeat(64)}",
            "archive_sha256=$archive" to "archive_sha256=${"c".repeat(64)}",
        )
        modifications.forEach { (from, to) -> assertFalse(from, verify(payload().replace(from, to))) }
        assertFalse(verify(appId = "org.peppey.fotoatlas"))
        assertFalse(verify(archiveHash = "c".repeat(64)))
        assertFalse(verify(manifestHash = "c".repeat(64)))
        assertFalse(verify(archiveHash = "A".repeat(64)))
    }

    @Test
    fun rejectsMalformedPayloadAndInvalidTimes() {
        listOf(
            payload().removeSuffix("\n"),
            payload().replace("\n", "\r\n"),
            payload() + "extra=value\n",
            payload().replace("purpose=private-test\n", ""),
            payload().replace("purpose=private-test\n", "purpose=private-test\npurpose=private-test\n"),
            payload().replace("not_before=1767225500", "not_before=01767225500"),
            payload().replace("not_before=1767225500", "not_before=1767225800"),
            payload().replace("expires=1767225700", "expires=1800000000"),
            payload().replace("expires=1767225700", "expires=9999999999"),
        ).forEach { assertFalse(verify(it)) }
        assertFalse(verify(time = null))
        assertFalse(verify(time = 0))
        assertFalse(verify(time = 1767225499L))
        assertTrue(verify(time = 1767225500L))
        assertFalse(verify(time = 1767225700L))
    }
}
