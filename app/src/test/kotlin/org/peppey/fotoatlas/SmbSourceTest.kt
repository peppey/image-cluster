package org.peppey.fotoatlas

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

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
            "Example Domain",
            "alice&bob",
        )

        assertTrue(!uri.contains("Example Domain"))
        assertTrue(!uri.contains("alice&bob"))
        assertTrue(!uri.contains("password"))
        val source = SmbSource.parse(uri)
        assertEquals("Example Domain", source.domain)
        assertEquals("alice&bob", source.username)
    }
}
