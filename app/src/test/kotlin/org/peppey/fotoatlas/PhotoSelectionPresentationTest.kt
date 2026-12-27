package org.peppey.fotoatlas

import org.junit.Assert.assertEquals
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

    @Test
    fun galleryColumnsFollowAvailableWindowWidth() {
        assertEquals(1, photoGridColumns(80, 112))
        assertEquals(1, photoGridColumns(223, 112))
        assertEquals(2, photoGridColumns(224, 112))
        assertEquals(3, photoGridColumns(336, 112))
        assertEquals(3, photoGridColumns(1000, 112))
    }
}
