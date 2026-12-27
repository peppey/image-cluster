package org.peppey.fotoatlas

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class PhotoSelectionPresentationTest {
    @Test
    fun firstSuccessfulPhotoSelectionStartsIndexing() {
        assertTrue(shouldIndexFirstPhotoSelection(false, 2, 2, false))
    }

    @Test
    fun selectionDoesNotStartUnintendedOrDuplicateScan() {
        assertFalse(shouldIndexFirstPhotoSelection(true, 1, 2, false))
        assertFalse(shouldIndexFirstPhotoSelection(false, 0, 0, false))
        assertFalse(shouldIndexFirstPhotoSelection(false, 1, 0, false))
        assertFalse(shouldIndexFirstPhotoSelection(false, 1, 1, true))
    }
}
