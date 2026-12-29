package org.peppey.fotoatlas

import org.junit.Assert.assertArrayEquals
import org.junit.Test

class ClipBpeTokenizerTest {
    @Test
    fun encodesEndOfWordAndPadsToDeclaredContext() {
        val tokenizer = ClipBpeTokenizer(
            mapOf("a</w>" to 7L, "b</w>" to 8L),
            emptyList(),
            manifest(),
        )

        assertArrayEquals(longArrayOf(1, 7, 8, 2, 0, 0, 0, 0), tokenizer.encode("a b"))
    }

    @Test
    fun appliesMergeRanksAndUnicodeByteEncoding() {
        val tokenizer = ClipBpeTokenizer(
            mapOf("ab</w>" to 9L, "Ã©</w>" to 10L),
            listOf("a b</w>", "Ã ©</w>"),
            manifest(),
        )

        assertArrayEquals(longArrayOf(1, 9, 2, 0, 0, 0, 0, 0), tokenizer.encode("ab"))
        assertArrayEquals(longArrayOf(1, 10, 2, 0, 0, 0, 0, 0), tokenizer.encode("É"))
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsInputLongerThanModelContext() {
        ClipBpeTokenizer(
            mapOf("a</w>" to 7L, "b</w>" to 8L, "c</w>" to 9L),
            emptyList(),
            manifest(contextLength = 4),
        ).encode("a b c")
    }

    private fun manifest(contextLength: Int = 8) = ModelManifest(
        name = "synthetic",
        version = "test",
        modelId = "open_clip:ViT-B-32:laion2b_s34b_b79k",
        checkpointSha256 = "a".repeat(64),
        sourceUrl = "https://example.invalid/checkpoint",
        licenseExpression = "LicenseRef-Test",
        exporter = "fotoatlas-android-export/1.0.0",
        embeddingDimensions = 2,
        imageInput = "pixels",
        imageOutput = "image_embedding",
        imageShape = longArrayOf(1, 3, 32, 32),
        textInput = "tokens",
        textOutput = "text_embedding",
        textShape = longArrayOf(1, contextLength.toLong()),
        contextLength = contextLength,
        startToken = 1,
        endToken = 2,
        padToken = 0,
        inputSize = 32,
        mean = floatArrayOf(0.5f, 0.5f, 0.5f),
        std = floatArrayOf(0.5f, 0.5f, 0.5f),
        digests = emptyMap(),
        profileHash = "0".repeat(64),
    )
}
