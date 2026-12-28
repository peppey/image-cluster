package org.peppey.fotoatlas

import android.net.Uri
import android.provider.DocumentsContract
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.assertEquals
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class SourceMetadataUriTest {
    @Test
    fun selectedTreeUsesItsRootDocumentUriWithoutChangingTheGrantedTree() {
        val tree = Uri.parse("content://com.android.externalstorage.documents/tree/primary%3APictures%2FExample")
        val root = sourceMetadataUri(tree)
        assertEquals("content://com.android.externalstorage.documents/tree/primary%3APictures%2FExample/document/primary%3APictures%2FExample", root.toString())
        assertEquals(DocumentsContract.getTreeDocumentId(tree), DocumentsContract.getDocumentId(root))
        assertEquals(tree.authority, root.authority)
    }

    @Test
    fun individualPhotoDocumentUriIsUnchanged() {
        val photo = Uri.parse("content://com.android.providers.media.documents/document/image%3A1")
        assertEquals(photo, sourceMetadataUri(photo))
    }
}
