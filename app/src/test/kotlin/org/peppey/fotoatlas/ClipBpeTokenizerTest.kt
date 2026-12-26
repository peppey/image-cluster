package org.peppey.fotoatlas

import org.junit.Assert.assertArrayEquals
import org.junit.Test

class ClipBpeTokenizerTest {
    @Test
    fun encodesEndOfWordAndPadsToDeclaredContext() {
        val manifest = ModelManifest(
            name = "synthetic",
            version = "test",
            embeddingDimensions = 2,
            imageInput = "pixels",
            imageOutput = "image_embedding",
            imageShape = longArrayOf(1, 3, 32, 32),
            textInput = "tokens",
            textOutput = "text_embedding",
            textShape = longArrayOf(1, 8),
            contextLength = 8,
            startToken = 1,
            endToken = 2,
            padToken = 0,
            inputSize = 32,
            mean = floatArrayOf(0.5f, 0.5f, 0.5f),
            std = floatArrayOf(0.5f, 0.5f, 0.5f),
            digests = emptyMap(),
            profileHash = "0".repeat(64),
        )
        val tokenizer = ClipBpeTokenizer(
            mapOf("a</w>" to 7L, "b</w>" to 8L),
            emptyList(),
            manifest,
        )

        assertArrayEquals(longArrayOf(1, 7, 8, 2, 0, 0, 0, 0), tokenizer.encode("a b"))
    }
}
