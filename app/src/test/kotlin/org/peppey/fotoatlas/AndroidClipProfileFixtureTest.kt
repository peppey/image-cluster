package org.peppey.fotoatlas

import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Test

class AndroidClipProfileFixtureTest {
    @Test
    fun sharedFixtureDefinesAndroidProfilePreprocessingTokenizerAndRanking() {
        val fixture = JSONObject(
            requireNotNull(javaClass.getResourceAsStream("/android_clip_profile_v1.json"))
                .bufferedReader()
                .use { it.readText() },
        )
        assertEquals("fotoatlas.android-clip-fixture.v1", fixture.getString("schema"))
        assertEquals("fotoatlas.android-onnx.v1", fixture.getString("android_profile"))
        assertNotEquals(fixture.getString("desktop_profile"), fixture.getString("android_profile"))

        val preprocessing = fixture.getJSONObject("preprocessing")
        val mean = preprocessing.getJSONArray("mean").toFloatArray()
        val std = preprocessing.getJSONArray("std").toFloatArray()
        val expectedPixels = preprocessing.getJSONArray("expected_chw").toFloatArray()
        val actualPixels = FloatArray(3)
        ModelImagePreprocessor.writeNormalizedArgb(
            preprocessing.getLong("argb").toInt(),
            mean,
            std,
            actualPixels,
            offset = 0,
            planeSize = 1,
        )
        assertArrayEquals(expectedPixels, actualPixels, 0.000001f)

        val tokenizerFixture = fixture.getJSONObject("tokenizer")
        val vocabularyJson = tokenizerFixture.getJSONObject("vocabulary")
        val vocabulary = buildMap {
            val keys = vocabularyJson.keys()
            while (keys.hasNext()) {
                val key = keys.next()
                put(key, vocabularyJson.getLong(key))
            }
        }
        val merges = tokenizerFixture.getJSONArray("merges").toStringList()
        val manifest = ModelManifest(
            name = "synthetic fixture",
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
            textShape = longArrayOf(1, tokenizerFixture.getInt("context_length").toLong()),
            contextLength = tokenizerFixture.getInt("context_length"),
            startToken = tokenizerFixture.getLong("start_token"),
            endToken = tokenizerFixture.getLong("end_token"),
            padToken = tokenizerFixture.getLong("pad_token"),
            inputSize = 32,
            mean = mean,
            std = std,
            digests = emptyMap(),
            profileHash = "0".repeat(64),
        )
        val tokens = ClipBpeTokenizer(vocabulary, merges, manifest)
            .encode(tokenizerFixture.getString("text"))
        assertArrayEquals(tokenizerFixture.getJSONArray("expected_tokens").toLongArray(), tokens)

        val ranking = fixture.getJSONObject("embedding_ranking")
        val candidates = ranking.getJSONArray("synthetic_image_embeddings").let { values ->
            (0 until values.length()).map { index ->
                val candidate = values.getJSONObject(index)
                PhotoVector(
                    candidate.getString("id"),
                    candidate.getJSONArray("vector").toFloatArray(),
                )
            }
        }
        val rankedIds = VectorMath.rank(
            ranking.getJSONArray("synthetic_text_embedding").toFloatArray(),
            candidates,
        ).map { it.id }
        assertEquals(ranking.getJSONArray("expected_ids").toStringList(), rankedIds)
    }

    private fun org.json.JSONArray.toFloatArray(): FloatArray =
        FloatArray(length()) { getDouble(it).toFloat() }

    private fun org.json.JSONArray.toLongArray(): LongArray =
        LongArray(length()) { getLong(it) }

    private fun org.json.JSONArray.toStringList(): List<String> =
        (0 until length()).map(::getString)
}
