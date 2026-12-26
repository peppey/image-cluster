package org.peppey.fotoatlas

import java.io.InputStream
import java.security.MessageDigest
import java.util.concurrent.CancellationException

internal object SourceIdentity {
    fun stableId(uri: String): String {
        require(uri.isNotBlank())
        return sha256(uri.toByteArray(Charsets.UTF_8))
    }

    fun sha256(input: InputStream, maxBytes: Long, isCancelled: () -> Boolean = { false }): String {
        require(maxBytes >= 0)
        val digest = MessageDigest.getInstance("SHA-256")
        val buffer = ByteArray(32 * 1024)
        var total = 0L
        while (true) {
            if (isCancelled()) throw CancellationException("Indexing cancelled")
            val count = input.read(buffer)
            if (count < 0) break
            if (isCancelled()) throw CancellationException("Indexing cancelled")
            total += count
            require(total <= maxBytes) { "File exceeds the indexing size limit" }
            digest.update(buffer, 0, count)
        }
        return digest.digest().toHex()
    }

    private fun sha256(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes).toHex()

    private fun ByteArray.toHex(): String =
        joinToString("") { "%02x".format(it.toInt() and 0xff) }
}
