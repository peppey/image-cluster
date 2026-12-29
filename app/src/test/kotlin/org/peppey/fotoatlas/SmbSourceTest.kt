package org.peppey.fotoatlas

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream

class SmbSourceTest {
    @Test
    fun canonicalUriIsStableAndDoesNotIncludePassword() {
        val uri = SmbSource.buildUri(
            " NAS.local ",
            " Photos ",
            "Family/2026",
            "LOCAL",
            "alice",
        )

        assertEquals("smb://nas.local:445/Photos/Family/2026?domain=LOCAL&user=alice", uri)
        assertTrue("..." !in uri)
        val source = SmbSource.parse(uri)
        assertEquals("nas.local", source.host)
        assertEquals("Photos", source.share)
        assertEquals("Family/2026", source.rootPath)
        assertEquals("LOCAL", source.domain)
        assertEquals("alice", source.username)
    }

    @Test
    fun canonicalRootRejectsTraversalAndEscapeSegments() {
        assertEquals("A/B", SmbSource.canonicalRoot("A\\\\B"))
        for (value in listOf("../secret", "A/../../secret", "/absolute", "A\\\\..\\\\secret")) {
            try {
                SmbSource.canonicalRoot(value)
                throw AssertionError("Expected traversal to fail")
            } catch (_: IllegalArgumentException) {
                assertTrue(true)
            }
        }
    }

    @Test
    fun buildUriRejectsUnsafeHostAndShareValues() {
        listOf("nas/../../x", "nas.example:445", "-nas").forEach { host ->
            try {
                SmbSource.buildUri(host, "Photos", "", "", "alice")
                throw AssertionError("Expected unsafe host to fail")
            } catch (_: IllegalArgumentException) {
                assertTrue(true)
            }
        }
        try {
            SmbSource.buildUri("nas.local", "../Photos", "", "", "alice")
            throw AssertionError("Expected unsafe share to fail")
        } catch (_: IllegalArgumentException) {
            assertTrue(true)
        }
        try {
            SmbSource.buildUri("nas.local", "Photos?backup", "", "", "alice")
            throw AssertionError("Expected URI-meta character to fail")
        } catch (_: IllegalArgumentException) {
            assertTrue(true)
        }
    }

    @Test
    fun usernameAndDomainAreUrlEncodedAndPasswordIsAbsent() {
        val uri = SmbSource.buildUri(
            "nas.local",
            "Photos",
            "Family",
            "Example & Domain=One%",
            "alice&bob=two+three% plus",
        )

        assertTrue(!uri.contains("Example & Domain"))
        assertTrue(!uri.contains("alice&bob"))
        assertTrue(!uri.contains("password"))
        val source = SmbSource.parse(uri)
        assertEquals("Example & Domain=One%", source.domain)
        assertEquals("alice&bob=two+three% plus", source.username)
    }

    @Test
    fun smbQueryRejectsDuplicateMalformedAndControlValues() {
        for (uri in listOf(
            "smb://nas.local:445/Photos?user=alice&user=bob",
            "smb://nas.local:445/Photos?user",
            "smb://nas.local:445/Photos?unknown=alice&user=bob",
            "smb://nas.local:445/Photos?user=alice&domain=%0A",
        )) {
            assertTrue(runCatching { SmbSource.parse(uri) }.isFailure)
        }
        for (username in listOf("alice\nbob", "\u0001alice")) {
            assertTrue(runCatching {
                SmbSource.buildUri("nas.local", "Photos", "", "", username)
            }.isFailure)
        }
    }

    @Test
    fun smbReadLimitRemains256MibAndRejectsReadsPastTheConfiguredLimit() {
        assertEquals(256L * 1024 * 1024, SmbSource.MAX_READ_BYTES)
        val guarded = BoundedSmbInputStream(ByteArrayInputStream(byteArrayOf(1, 2, 3)), maxBytes = 2)
        val buffer = ByteArray(2)

        assertEquals(2, guarded.read(buffer))
        assertTrue(runCatching { guarded.read() }.isFailure)
    }
}
