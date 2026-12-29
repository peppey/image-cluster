package org.peppey.fotoatlas

import kotlin.math.sqrt

internal data class RankedVector(val id: String, val vector: FloatArray, val score: Float)
internal data class PhotoVector(val id: String, val vector: FloatArray)
internal data class PhotoCluster(val id: Int, val members: List<PhotoVector>, val center: FloatArray)

internal object VectorMath {
    fun normalize(vector: FloatArray): FloatArray {
        require(vector.isNotEmpty() && vector.all(Float::isFinite))
        val norm = sqrt(vector.sumOf { it.toDouble() * it })
        require(norm > 0.0 && norm.isFinite())
        return FloatArray(vector.size) { (vector[it] / norm).toFloat() }
    }

    fun rank(query: FloatArray, candidates: List<PhotoVector>): List<RankedVector> {
        val normalizedQuery = normalize(query)
        return candidates.mapNotNull { candidate ->
            if (candidate.vector.size != normalizedQuery.size) return@mapNotNull null
            val normalized = runCatching { normalize(candidate.vector) }.getOrNull() ?: return@mapNotNull null
            val score = normalizedQuery.indices.sumOf { normalizedQuery[it].toDouble() * normalized[it] }
            RankedVector(candidate.id, normalized, score.toFloat())
        }.sortedWith(compareByDescending<RankedVector> { it.score }.thenBy { it.id })
    }

    fun search(
        query: FloatArray,
        candidates: List<PhotoVector>,
        allowedIds: Set<String>,
        limit: Int,
    ): List<RankedVector> {
        require(limit > 0)
        return rank(query, candidates.filter { it.id in allowedIds }).take(limit)
    }

    fun cluster(candidates: List<PhotoVector>, similarityThreshold: Float = 0.78f): List<PhotoCluster> {
        require(similarityThreshold in -1f..1f)
        val valid = candidates.mapNotNull { vector ->
            runCatching { PhotoVector(vector.id, normalize(vector.vector)) }.getOrNull()
        }.sortedBy { it.id }
        val parent = IntArray(valid.size) { it }
        fun root(index: Int): Int {
            var cursor = index
            while (parent[cursor] != cursor) {
                parent[cursor] = parent[parent[cursor]]
                cursor = parent[cursor]
            }
            return cursor
        }
        for (left in valid.indices) {
            for (right in left + 1 until valid.size) {
                if (valid[left].vector.size != valid[right].vector.size) continue
                val cosine = valid[left].vector.indices.sumOf {
                    valid[left].vector[it].toDouble() * valid[right].vector[it]
                }
                if (cosine >= similarityThreshold) {
                    val leftRoot = root(left)
                    val rightRoot = root(right)
                    if (leftRoot != rightRoot) parent[rightRoot] = leftRoot
                }
            }
        }
        return valid.indices.groupBy(::root).values
            .filter { it.size >= 2 }
            .map { indices ->
                val members = indices.map(valid::get)
                val center = normalize(FloatArray(members.first().vector.size) { dimension ->
                    members.sumOf { it.vector[dimension].toDouble() }.toFloat()
                })
                PhotoCluster(members.first().id.hashCode() and Int.MAX_VALUE, members, center)
            }
            .sortedBy { it.members.first().id }
    }
}
