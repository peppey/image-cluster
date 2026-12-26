package org.peppey.fotoatlas

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class VectorMathTest {
    @Test
    fun cosineRankingIsNormalizedDeterministicAndDimensionSafe() {
        val ranked = VectorMath.rank(
            floatArrayOf(3f, 0f),
            listOf(
                PhotoVector("b", floatArrayOf(8f, 0f)),
                PhotoVector("a", floatArrayOf(1f, 0f)),
                PhotoVector("c", floatArrayOf(0f, 1f)),
                PhotoVector("wrong-dimension", floatArrayOf(1f)),
            ),
        )

        assertEquals(listOf("a", "b", "c"), ranked.map { it.id })
        assertEquals(1f, ranked[0].score, 0.00001f)
        assertTrue(ranked.all {
            kotlin.math.abs(it.vector.fold(0.0) { sum, value -> sum + value * value } - 1.0) < 0.00001
        })
    }

    @Test
    fun semanticSearchRanksCandidatesBeforeApplyingDisplayLimit() {
        val candidates = (0 until 80).map { index ->
            PhotoVector("photo-$index", if (index == 79) floatArrayOf(1f, 0f) else floatArrayOf(0f, 1f))
        }

        val results = VectorMath.search(
            floatArrayOf(1f, 0f),
            candidates,
            candidates.map { it.id }.toSet(),
            limit = 60,
        )

        assertEquals("photo-79", results.first().id)
        assertEquals(60, results.size)
    }

    @Test
    fun clustersAreDeterministicAndAccessibleAsMemberLists() {
        val clusters = VectorMath.cluster(
            listOf(
                PhotoVector("red-a", floatArrayOf(1f, 0f)),
                PhotoVector("red-b", floatArrayOf(0.99f, 0.01f)),
                PhotoVector("blue-a", floatArrayOf(0f, 1f)),
                PhotoVector("blue-b", floatArrayOf(0.01f, 0.99f)),
            ),
        )

        assertEquals(listOf(listOf("blue-a", "blue-b"), listOf("red-a", "red-b")),
            clusters.map { it.members.map(PhotoVector::id) })
    }

    @Test(expected = IllegalArgumentException::class)
    fun zeroVectorsAreRejected() {
        VectorMath.normalize(floatArrayOf(0f, 0f))
    }
}
