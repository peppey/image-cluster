package org.peppey.fotoatlas

import java.security.KeyFactory
import java.security.Signature
import java.security.interfaces.RSAPublicKey
import java.security.spec.X509EncodedKeySpec

internal object PrivateTestApprovalVerifier {
    private const val APP_ID = "org.peppey.fotoatlas.privatetest"
    private const val MODEL_ID = "open_clip:ViT-B-32:laion2b_s34b_b79k"
    private const val CHECKPOINT = "ac4f8c4b88af6d963118cbf40ad93176d092abbedfcb752601ae1866352656e6"
    private const val SOURCE = "https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
    private const val CHECKPOINT_SOURCE =
        "https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K/blob/main/open_clip_model.safetensors"
    private const val EARLIEST = 1735689600L
    private const val LATEST = 4102444800L
    private const val MAX_VALIDITY = 366L * 24 * 60 * 60
    private val hash = Regex("[0-9a-f]{64}")
    private val timestamp = Regex("[1-9][0-9]{0,9}")
    private val fields = listOf(
        "version", "purpose", "application_id", "model_id", "profile", "checkpoint_sha256",
        "source_url", "manifest_sha256", "archive_sha256", "not_before", "expires",
    )

    fun verify(
        payload: ByteArray?,
        signature: ByteArray?,
        trustedPublicKeySpki: ByteArray?,
        applicationId: String,
        actualArchiveSha256: String,
        actualManifestSha256: String,
        nowEpochSeconds: Long?,
    ): Boolean {
        if (payload == null || payload.size !in 1..2048 ||
            signature == null || signature.size !in 256..512 ||
            trustedPublicKeySpki == null || trustedPublicKeySpki.size !in 1..1024 ||
            applicationId != APP_ID || !hash.matches(actualArchiveSha256) ||
            !hash.matches(actualManifestSha256) || nowEpochSeconds == null ||
            nowEpochSeconds !in EARLIEST until LATEST
        ) return false

        return try {
            if (payload.any { (it.toInt() and 0xff) !in 0x20..0x7e && it != 10.toByte() }) return false
            val text = payload.toString(Charsets.US_ASCII)
            if (!text.endsWith('\n')) return false
            val lines = text.dropLast(1).split('\n')
            if (lines.size != fields.size) return false
            val values = fields.indices.map { index ->
                val prefix = fields[index] + "="
                if (!lines[index].startsWith(prefix)) return false
                lines[index].substring(prefix.length)
            }
            if (values[0] != "fotoatlas.private-test-approval.v1" ||
                values[1] != "private-test" || values[2] != APP_ID ||
                values[3] != MODEL_ID || values[4] != "fotoatlas.android-onnx.v1" ||
                values[5] != CHECKPOINT || (values[6] != SOURCE && values[6] != CHECKPOINT_SOURCE) ||
                values[7] != actualManifestSha256 || values[8] != actualArchiveSha256 ||
                !timestamp.matches(values[9]) || !timestamp.matches(values[10])
            ) return false
            val start = values[9].toLong()
            val end = values[10].toLong()
            if (start < EARLIEST || end > LATEST || end <= start ||
                end - start > MAX_VALIDITY || nowEpochSeconds < start || nowEpochSeconds >= end
            ) return false
            val key = KeyFactory.getInstance("RSA")
                .generatePublic(X509EncodedKeySpec(trustedPublicKeySpki)) as? RSAPublicKey ?: return false
            if (key.modulus.bitLength() !in 2048..4096) return false
            Signature.getInstance("SHA256withRSA").run {
                initVerify(key)
                update(payload)
                verify(signature)
            }
        } catch (_: Exception) {
            false
        }
    }
}
