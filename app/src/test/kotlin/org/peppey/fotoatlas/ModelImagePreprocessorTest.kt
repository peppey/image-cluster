package org.peppey.fotoatlas

import org.junit.Assert.assertEquals
import org.junit.Test

class ModelImagePreprocessorTest {
    @Test
    fun compositesAlphaOverWhiteAndWritesRgbPlanesBeforeNormalization() {
        val output = FloatArray(3)

        ModelImagePreprocessor.writeNormalizedArgb(
            pixel = 0x80ff0000.toInt(),
            mean = floatArrayOf(0.5f, 0.5f, 0.5f),
            std = floatArrayOf(0.5f, 0.5f, 0.5f),
            destination = output,
            offset = 0,
            planeSize = 1,
        )

        assertEquals(1f, output[0], 0.0001f)
        assertEquals(-0.0039f, output[1], 0.005f)
        assertEquals(-0.0039f, output[2], 0.005f)
    }
}
