package org.peppey.fotoatlas

import java.io.ByteArrayInputStream
import java.util.concurrent.CancellationException
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SourceIdentityTest {
    @Test
    fun stableIdIsDeterministicAndDoesNotExposeUri() {
        val uri = "content://provider/tree/private-family-folder"

        val id = SourceIdentity.stableId(uri)

        assertEquals(id, SourceIdentity.stableId(uri))
        assertNotEquals(uri, id)
        assertTrue(id.matches(Regex("[0-9a-f]{64}")))
    }

    @Test
    fun contentHashUsesSha256() {
        val hash = SourceIdentity.sha256(ByteArrayInputStream("abc".toByteArray()), 3)

        assertEquals("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", hash)
    }

    @Test(expected = IllegalArgumentException::class)
    fun contentHashRejectsOverLimitInput() {
        SourceIdentity.sha256(ByteArrayInputStream(byteArrayOf(1, 2)), 1)
    }

    @Test(expected = CancellationException::class)
    fun contentHashChecksCancellationBetweenReads() {
        var checks = 0
        SourceIdentity.sha256(ByteArrayInputStream(byteArrayOf(1, 2)), 10) {
            ++checks >= 3
        }
    }

    @Test(expected = IllegalArgumentException::class)
    fun emptySourceUriIsRejected() {
        SourceIdentity.stableId(" ")
    }
}
