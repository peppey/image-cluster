package org.peppey.fotoatlas

import com.hierynomus.msdtyp.AccessMask
import com.hierynomus.msfscc.FileAttributes
import com.hierynomus.msfscc.fileinformation.FileIdBothDirectoryInformation
import com.hierynomus.mssmb2.SMB2CreateDisposition
import com.hierynomus.mssmb2.SMB2Dialect
import com.hierynomus.mssmb2.SMB2ShareAccess
import com.hierynomus.mssmb2.SMB2CreateOptions
import com.hierynomus.smbj.SMBClient
import com.hierynomus.smbj.SmbConfig
import com.hierynomus.smbj.auth.AuthenticationContext
import com.hierynomus.smbj.share.DiskShare
import com.hierynomus.smbj.share.File
import java.io.InputStream
import java.net.URI
import java.net.URLDecoder
import java.net.URLEncoder
import java.util.EnumSet
import java.util.concurrent.TimeUnit

internal data class SmbSource(
    val host: String,
    val port: Int,
    val share: String,
    val rootPath: String,
    val domain: String,
    val username: String,
) {
    val uri: String
        get() = "smb://${host.lowercase()}:$port/$share${if (rootPath.isEmpty()) "" else "/$rootPath"}"

    companion object {
        const val MAX_READ_BYTES = 256L * 1024 * 1024

        fun parse(sourceUri: String): SmbSource {
            val uri = URI(sourceUri)
            require(uri.scheme.equals("smb", ignoreCase = true))
            val host = uri.host?.trim()?.lowercase().orEmpty()
            require(host.isNotBlank() && uri.port in -1..65535)
            require(uri.port == -1 || uri.port == 445)
            val parts = uri.path.orEmpty().split('/').filter(String::isNotBlank).map {
                URLDecoder.decode(it, Charsets.UTF_8.name())
            }
            require(parts.isNotEmpty())
            val share = canonicalSegment(parts.first(), "Share")
            val root = parts.drop(1).joinToString("/") {
                canonicalSegment(it, "Root path")
            }
            val query = uri.rawQuery?.split('&')?.fold(mutableMapOf<String, String>()) { values, component ->
                val pair = component.split('=', limit = 2)
                require(pair.size == 2) { "Malformed SMB source query" }
                val key = URLDecoder.decode(pair[0], Charsets.UTF_8.name())
                require(key in setOf("domain", "user")) { "Unknown SMB source query field" }
                require(key !in values) { "Duplicate SMB source query field" }
                values[key] = URLDecoder.decode(pair[1], Charsets.UTF_8.name())
                values
            }.orEmpty()
            val domain = query["domain"].orEmpty()
                .also { require(it.length <= 128 && it.none(Char::isISOControl)) }
            val username = query["user"].orEmpty()
                .also { require(it.isNotBlank() && it.length <= 128 && it.none(Char::isISOControl)) }
            require(username.isNotBlank())
            return SmbSource(
                host = host,
                port = 445,
                share = share,
                rootPath = root,
                domain = domain,
                username = username,
            )
        }

        fun buildUri(host: String, share: String, rootPath: String, domain: String, username: String): String {
            val cleanHost = host.trim().lowercase()
            require(cleanHost.matches(Regex("[a-z0-9](?:[a-z0-9.-]{0,252}[a-z0-9])?")))
            require(cleanHost.split('.').all { it.length <= 63 })
            val cleanShare = canonicalSegment(share, "Share")
            val cleanRoot = canonicalRoot(rootPath)
            val cleanDomain = domain.trim().take(128)
            val cleanUser = username.trim().take(128)
            require(cleanUser.isNotBlank())
            require(cleanDomain.none(Char::isISOControl))
            require(cleanUser.none(Char::isISOControl))
            val query = buildList {
                if (cleanDomain.isNotBlank()) {
                    add("domain=${URLEncoder.encode(cleanDomain, Charsets.UTF_8.name())}")
                }
                add("user=${URLEncoder.encode(cleanUser, Charsets.UTF_8.name())}")
            }.joinToString("&")
            val encodedShare = URLEncoder.encode(cleanShare, Charsets.UTF_8.name()).replace("+", "%20")
            val encodedRoot = if (cleanRoot.isEmpty()) "" else "/" + cleanRoot
                .split('/').joinToString("/") {
                    URLEncoder.encode(it, Charsets.UTF_8.name()).replace("+", "%20")
                }
            val path = "/$encodedShare$encodedRoot"
            return "smb://$cleanHost:445$path?$query"
        }

        fun canonicalRoot(path: String): String {
            require(path.isBlank() || (!path.startsWith('/') && !path.startsWith('\\')))
            return path.replace('\\', '/').split('/')
                .filter(String::isNotBlank)
                .also {
                    require(it.size <= 64)
                    it.forEach { segment -> canonicalSegment(segment, "Root path") }
                }.joinToString("/")
        }

        private fun canonicalSegment(segment: String, label: String): String {
            val value = segment.trim()
            require(value.isNotBlank() && value.length <= 255)
            require(value != "." && value != "..")
            require(value.none {
                it == '/' || it == '\\' || it == ':' || it == '?' || it == '#' ||
                    it == '%' || it == '\u0000' || it.isISOControl()
            })
            return value
        }
    }

    data class Entry(
        val relativePath: String,
        val name: String,
        val directory: Boolean,
        val size: Long,
        val modifiedMillis: Long,
    )

    fun openRead(relativePath: String, credentials: SmbCredentials): InputStream {
        val safeRelative = canonicalReadPath(relativePath)
        val client = createClient()
        val connection = client.connect(host, port)
        var session: com.hierynomus.smbj.session.Session? = null
        try {
            val auth = AuthenticationContext(username, credentials.password.copyOf(), domain.ifBlank { null })
            session = connection.authenticate(auth)
            val shareObject = session!!.connectShare(share)
            require(shareObject is DiskShare) { "The selected share is not a disk share" }
            val disk = shareObject as DiskShare
            val file = disk.open(
                safeRelative,
                EnumSet.of(AccessMask.GENERIC_READ),
                EnumSet.of(FileAttributes.FILE_ATTRIBUTE_NORMAL),
                EnumSet.of(SMB2ShareAccess.FILE_SHARE_READ),
                SMB2CreateDisposition.FILE_OPEN,
                EnumSet.of(SMB2CreateOptions.FILE_NON_DIRECTORY_FILE),
            ) as File
            val establishedSession = session!!
            val source = file.getInputStream()
            return BoundedSmbInputStream(source, MAX_READ_BYTES) {
                runCatching { establishedSession.close() }
                runCatching { connection.close(true) }
                client.close()
            }
        } catch (failure: Exception) {
            runCatching { session?.close() }
            runCatching { connection.close(true) }
            client.close()
            throw failure
        }
    }

    fun listRecursively(credentials: SmbCredentials, isCancelled: () -> Boolean): List<Entry> {
        val result = mutableListOf<Entry>()
        val client = createClient()
        val connection = client.connect(host, port)
        try {
            val auth = AuthenticationContext(username, credentials.password.copyOf(), domain.ifBlank { null })
            val session = connection.authenticate(auth)
            try {
                val shareObject = session.connectShare(share)
                require(shareObject is DiskShare) { "The selected share is not a disk share" }
                val disk = shareObject as DiskShare
                val base = if (rootPath.isEmpty()) "" else rootPath
                val pending = ArrayDeque<Pair<String, Int>>()
                pending.add(base to 0)
                var rows = 0
                while (pending.isNotEmpty()) {
                    if (isCancelled()) throw java.util.concurrent.CancellationException("SMB scan cancelled")
                    val (directoryPath, depth) = pending.removeFirst()
                    require(depth <= 64)
                    val directory = disk.openDirectory(
                        directoryPath,
                        EnumSet.of(AccessMask.GENERIC_READ),
                        EnumSet.of(FileAttributes.FILE_ATTRIBUTE_DIRECTORY),
                        EnumSet.of(SMB2ShareAccess.FILE_SHARE_READ),
                        SMB2CreateDisposition.FILE_OPEN,
                        null,
                    )
                    directory.use {
                        for (info in it.list(FileIdBothDirectoryInformation::class.java)) {
                            if (isCancelled()) throw java.util.concurrent.CancellationException("SMB scan cancelled")
                            val name = info.fileName
                            if (name == "." || name == "..") continue
                            rows++
                            require(rows <= 50_000) { "SMB folder scan limit reached" }
                            canonicalSegment(name, "File name")
                            val relative = if (directoryPath.isEmpty()) name else "$directoryPath/$name"
                            canonicalReadPath(relative)
                            val isDirectory = (info.fileAttributes and
                                FileAttributes.FILE_ATTRIBUTE_DIRECTORY.getValue()) != 0L
                            val isReparse = (info.fileAttributes and
                                FileAttributes.FILE_ATTRIBUTE_REPARSE_POINT.getValue()) != 0L
                            require(!isReparse) {
                                "Reparse points and symlinks are not followed"
                            }
                            if (isDirectory) {
                                require(depth + 1 <= 64)
                                pending.add(relative to depth + 1)
                            } else {
                                val mime = mimeType(name)
                                if (mime.startsWith("image/")) {
                                    result += Entry(
                                        relativePath = relative,
                                        name = name,
                                        directory = false,
                                        size = info.endOfFile,
                                        modifiedMillis = info.lastWriteTime.toEpochMillis(),
                                    )
                                }
                            }
                        }
                    }
                }
            } finally {
                runCatching { session.close() }
            }
        } finally {
            runCatching { connection.close(true) }
            client.close()
        }
        return result
    }

    private fun canonicalReadPath(path: String): String {
        val relative = path.replace('\\', '/')
        require(relative.isNotBlank())
        require(!relative.startsWith('/'))
        val segments = relative.split('/')
        require(segments.size <= 64)
        segments.forEach { canonicalSegment(it, "Read path") }
        val candidate = segments.joinToString("/")
        if (rootPath.isNotEmpty()) {
            require(candidate == rootPath || candidate.startsWith("$rootPath/")) {
                "Read path leaves the selected SMB root"
            }
        }
        return candidate
    }

    private fun createClient(): SMBClient {
        val config = SmbConfig.builder()
            .withDialects(
                SMB2Dialect.SMB_3_1_1,
                SMB2Dialect.SMB_3_0_2,
                SMB2Dialect.SMB_3_0,
                SMB2Dialect.SMB_2_1,
            )
            .withSigningRequired(true)
            .withSigningEnabled(true)
            .withEncryptData(true)
            .withDfsEnabled(false)
            .withTimeout(10, TimeUnit.SECONDS)
            .withSoTimeout(10, TimeUnit.SECONDS)
            .withDirectoryLeasingEnabled(false)
            .build()
        return SMBClient(config)
    }

    private fun mimeType(name: String): String =
        when (name.substringAfterLast('.', "").lowercase()) {
            "jpg", "jpeg" -> "image/jpeg"
            "png" -> "image/png"
            "gif" -> "image/gif"
            "webp" -> "image/webp"
            "bmp" -> "image/bmp"
            "heic", "heif" -> "image/heif"
            else -> ""
        }

}

internal data class SmbCredentials(val password: CharArray) {
    fun clear() {
        password.fill('\u0000')
    }
}

internal class BoundedSmbInputStream(
    private val source: InputStream,
    private val maxBytes: Long = SmbSource.MAX_READ_BYTES,
    private val onClose: () -> Unit = {},
) : InputStream() {
    private var bytesRead = 0L

    override fun read(): Int {
        val value = source.read()
        if (value >= 0) account(1)
        return value
    }

    override fun read(buffer: ByteArray, offset: Int, length: Int): Int {
        val count = source.read(buffer, offset, length)
        if (count > 0) account(count.toLong())
        return count
    }

    override fun close() {
        try {
            source.close()
        } finally {
            onClose()
        }
    }

    private fun account(count: Long) {
        require(maxBytes >= 0 && count <= maxBytes - bytesRead) {
            "SMB file exceeds read limit"
        }
        bytesRead += count
    }
}
