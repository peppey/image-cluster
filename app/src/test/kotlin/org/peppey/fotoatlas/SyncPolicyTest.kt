package org.peppey.fotoatlas

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SyncPolicyTest {
    @Test
    fun missingPhotosArePrunedOnlyAfterACompleteUncancelledScan() {
        assertTrue(SyncPolicy.shouldPruneMissingPhotos(scanComplete = true, cancelled = false))
        assertFalse(SyncPolicy.shouldPruneMissingPhotos(scanComplete = false, cancelled = false))
        assertFalse(SyncPolicy.shouldPruneMissingPhotos(scanComplete = true, cancelled = true))
    }
}
