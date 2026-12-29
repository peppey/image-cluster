package org.peppey.fotoatlas

internal object SyncPolicy {
    fun shouldPruneMissingPhotos(scanComplete: Boolean, cancelled: Boolean): Boolean =
        scanComplete && !cancelled
}
