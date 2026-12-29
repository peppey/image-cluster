package org.peppey.fotoatlas

import android.graphics.Bitmap
import android.graphics.Color
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

@RunWith(AndroidJUnit4::class)
class PhotoBitmapDecoderRegressionTest {
    @Test
    fun decodesSmallAndDownsamplesLargeSyntheticPng() {
        assertDecodedSize(128, 128, 224, 128, 128)
        assertDecodedSize(640, 320, 160, 160, 80)
    }

    private fun assertDecodedSize(
        width: Int,
        height: Int,
        maxDimension: Int,
        expectedWidth: Int,
        expectedHeight: Int,
    ) {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val fixture = File.createTempFile("synthetic-decoder-", ".png", context.cacheDir)
        val original = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        try {
            original.eraseColor(Color.rgb(40, 120, 80))
            fixture.outputStream().use { assertTrue(original.compress(Bitmap.CompressFormat.PNG, 100, it)) }
            val decoded = PhotoBitmapDecoder.decode(fixture, maxDimension)
            assertNotNull(decoded)
            try {
                assertEquals(expectedWidth, decoded!!.width)
                assertEquals(expectedHeight, decoded.height)
                assertEquals(Color.rgb(40, 120, 80), decoded.getPixel(0, 0))
            } finally {
                decoded?.recycle()
            }
        } finally {
            original.recycle()
            fixture.delete()
        }
    }
}
