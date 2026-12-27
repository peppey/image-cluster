package org.peppey.fotoatlas

import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

internal data class ClusterIsland(
    val clusterIndex: Int,
    val stableKey: String,
    val label: String,
    val imageCount: Int,
    val centerX: Float,
    val centerY: Float,
    val radius: Float,
)

internal object ClusterLandscapeLayout {
    fun layout(
        clusters: List<PhotoCluster>,
        width: Float,
        height: Float,
        preferredCellSize: Float = 112f,
    ): List<ClusterIsland> {
        if (clusters.isEmpty() || !width.isFinite() || !height.isFinite() ||
            width <= 0f || height <= 0f
        ) return emptyList()
        require(preferredCellSize.isFinite() && preferredCellSize > 0f)

        val entries: List<Triple<Int, List<PhotoVector>, Pair<String, String>>> =
            clusters.mapIndexedNotNull { index, cluster ->
            val members = cluster.members.distinctBy(PhotoVector::id).sortedBy(PhotoVector::id)
            if (members.isEmpty()) null else {
                val memberIds = members.map(PhotoVector::id)
                val stableKey = memberIds.joinToString("") { "${it.length}:$it;" }
                val centerKey = cluster.center.joinToString(",") { java.lang.Float.toHexString(it) }
                val stableOrderKey = "${cluster.id}|$centerKey"
                Triple(index, members, stableKey to stableOrderKey)
            }
        }.sortedWith(compareBy({ it.third.first }, { it.third.second }))
        if (entries.isEmpty()) return emptyList()

        val maxCount = entries.maxOf { it.second.size }
        val radii = entries.map { (_, members, _) ->
            val countScale = sqrt(members.size.toFloat() / maxCount)
            (minOf(width, height, preferredCellSize) * (0.32f + 0.06f * countScale))
                .coerceAtLeast(10f)
        }
        val targets = cosineTargets(entries, clusters, width, height, radii)
        val placed = packDeterministically(entries, radii, targets, width, height)

        return placed.mapIndexed { position, island ->
            island.copy(label = "Gruppe ${position + 1}")
        }
    }

    private fun cosineTargets(
        entries: List<Triple<Int, List<PhotoVector>, Pair<String, String>>>,
        clusters: List<PhotoCluster>,
        width: Float,
        height: Float,
        radii: List<Float>,
    ): List<Pair<Float, Float>> {
        if (radii.any { !it.isFinite() || it <= 0f || it * 2f >= width || it * 2f >= height }) {
            return gridTargets(entries, width, height, radii)
        }
        val normalized = entries.map { (clusterIndex, _, _) ->
            runCatching { VectorMath.normalize(clusters[clusterIndex].center) }.getOrNull()
        }
        val validDimension = normalized.firstOrNull()?.size
        if (validDimension == null || normalized.size < 2 ||
            normalized.any { it == null || it.size != validDimension }
        ) return gridTargets(entries, width, height, radii)

        val centers = normalized.map { it!! }
        val gram = Array(centers.size) { row ->
            DoubleArray(centers.size) { column ->
                centers[row].indices.sumOf { dimension ->
                    centers[row][dimension].toDouble() * centers[column][dimension]
                }
            }
        }
        val first = principalComponent(gram) ?: return gridTargets(entries, width, height, radii)
        val deflated = gram.map { it.copyOf() }.toTypedArray()
        deflate(deflated, first)
        val second = principalComponent(deflated) ?: return gridTargets(entries, width, height, radii)
        val firstCoords = centers.indices.map {
            (first.vector[it] * sqrt(first.eigenvalue.coerceAtLeast(0.0))).toFloat()
        }
        val secondCoords = centers.indices.map {
            (second.vector[it] * sqrt(second.eigenvalue.coerceAtLeast(0.0))).toFloat()
        }
        if (!firstCoords.all { it.isFinite() } || !secondCoords.all { it.isFinite() }) {
            return gridTargets(entries, width, height, radii)
        }
        var firstMinValue = Float.POSITIVE_INFINITY
        var firstMaxValue = Float.NEGATIVE_INFINITY
        var secondMinValue = Float.POSITIVE_INFINITY
        var secondMaxValue = Float.NEGATIVE_INFINITY
        for (index in firstCoords.indices) {
            if (firstCoords[index] < firstMinValue) firstMinValue = firstCoords[index]
            if (firstCoords[index] > firstMaxValue) firstMaxValue = firstCoords[index]
            if (secondCoords[index] < secondMinValue) secondMinValue = secondCoords[index]
            if (secondCoords[index] > secondMaxValue) secondMaxValue = secondCoords[index]
        }
        val firstRange = firstMaxValue - firstMinValue
        val secondRange = secondMaxValue - secondMinValue
        if (!firstRange.isFinite() || !secondRange.isFinite() ||
            (firstRange == 0f && secondRange == 0f)
        ) return gridTargets(entries, width, height, radii)

        return centers.indices.map { index ->
            val x = if (firstRange == 0f) width / 2f else
                radii[index] + (width - 2f * radii[index]) *
                (firstCoords[index] - firstMinValue) / firstRange
            val y = if (secondRange == 0f) height / 2f else
                radii[index] + (height - 2f * radii[index]) *
                (secondCoords[index] - secondMinValue) / secondRange
            Pair(
                x.coerceIn(radii[index], width - radii[index]).coerceAtLeast(0f),
                y.coerceIn(radii[index], height - radii[index]).coerceAtLeast(0f),
            )
        }
    }

    private data class EigenResult(val eigenvalue: Double, val vector: DoubleArray)

    private fun principalComponent(matrix: Array<DoubleArray>): EigenResult? {
        val size = matrix.size
        if (size == 0) return null
        val seeds = mutableListOf<DoubleArray>()
        seeds += DoubleArray(size) { 1.0 / sqrt(size.toDouble()) }
        seeds += DoubleArray(size) { if (it == 0) 1.0 else 0.0 }
        if (size > 1) seeds += DoubleArray(size) { if (it == size / 2) 1.0 else 0.0 }
        if (size > 2) seeds += DoubleArray(size) { if (it == size - 1) 1.0 else 0.0 }

        var best: EigenResult? = null
        for (seed in seeds) {
            val vector = seed.copyOf()
            repeat(18) {
                val next = DoubleArray(size)
                for (row in 0 until size) {
                    var sum = 0.0
                    for (column in 0 until size) sum += matrix[row][column] * vector[column]
                    next[row] = sum
                }
                val norm = sqrt(next.sumOf { it * it })
                if (!norm.isFinite() || norm <= 1e-10) return@repeat
                for (index in 0 until size) vector[index] = next[index] / norm
            }
            val product = DoubleArray(size)
            for (row in 0 until size) {
                var sum = 0.0
                for (column in 0 until size) sum += matrix[row][column] * vector[column]
                product[row] = sum
            }
            val eigenvalue = vector.indices.sumOf { vector[it] * product[it] }
            if (!eigenvalue.isFinite() || eigenvalue <= 1e-10) continue
            val largestMagnitude = vector.indices.maxByOrNull { kotlin.math.abs(vector[it]) } ?: 0
            if (vector[largestMagnitude] < 0.0) {
                for (index in vector.indices) vector[index] = -vector[index]
            }
            val previousEigenvalue = best?.eigenvalue ?: Double.NEGATIVE_INFINITY
            if (eigenvalue > previousEigenvalue) {
                best = EigenResult(eigenvalue, vector.copyOf())
            }
        }
        return best
    }

    private fun deflate(matrix: Array<DoubleArray>, eigen: EigenResult) {
        for (row in matrix.indices) {
            for (column in matrix.indices) {
                matrix[row][column] -= eigen.eigenvalue * eigen.vector[row] * eigen.vector[column]
            }
        }
    }

    private fun gridTargets(
        entries: List<Triple<Int, List<PhotoVector>, Pair<String, String>>>,
        width: Float,
        height: Float,
        radii: List<Float>,
    ): List<Pair<Float, Float>> {
        val columns = (width / preferredGridCell(entries, radii, width, height))
            .toInt().coerceAtLeast(1).coerceAtMost(entries.size)
        val rows = ceil(entries.size.toDouble() / columns).toInt()
        val cellWidth = width / columns
        val cellHeight = height / rows
        return entries.indices.map { position ->
            val row = position / columns
            val column = position % columns
            Pair((column + 0.5f) * cellWidth, (row + 0.5f) * cellHeight)
        }
    }

    private fun preferredGridCell(
        entries: List<Triple<Int, List<PhotoVector>, Pair<String, String>>>,
        radii: List<Float>,
        width: Float,
        height: Float,
    ): Float = if (radii.isEmpty()) 112f else
        (radii.maxOrNull()!! * 2f + 16f).coerceAtLeast(112f).coerceAtMost(
            minOf(width, height),
        )

    private fun packDeterministically(
        entries: List<Triple<Int, List<PhotoVector>, Pair<String, String>>>,
        radii: List<Float>,
        targets: List<Pair<Float, Float>>,
        width: Float,
        height: Float,
    ): List<ClusterIsland> {
        val order = entries.indices.sortedWith(
            compareByDescending<Int> { radii[it] }.thenBy { entries[it].third.first },
        )
        val placed = mutableListOf<ClusterIsland>()
        order.forEach { index ->
            val (clusterIndex, members, keys) = entries[index]
            val radius = radii[index].coerceAtMost(width / 2f).coerceAtMost(height / 2f)
            val target = targets[index]
            var best: Pair<Float, Float>? = null
            var bestDistance = Float.POSITIVE_INFINITY
            val candidateStep = (radius * 0.25f).coerceAtLeast(4f)
            val maxRing = (width / candidateStep).toInt().coerceAtMost(40)
            for (ring in 0..maxRing) {
                val steps = if (ring == 0) 1 else 24
                for (step in 0 until steps) {
                    val angle = if (ring == 0) 0f else
                        (2.0 * Math.PI * step / steps).toFloat()
                    val distance = ring * candidateStep
                    val x = if (ring == 0) target.first else target.first + cos(angle) * distance
                    val y = if (ring == 0) target.second else target.second + sin(angle) * distance
                    if (!canPlace(placed, x, y, radius, width, height)) continue
                    val targetDistance = kotlin.math.hypot(x - target.first, y - target.second)
                    if (targetDistance < bestDistance) {
                        bestDistance = targetDistance
                        best = Pair(x, y)
                    }
                }
                if (best != null && ring >= 4) break
            }
            val position = best ?: return@forEach
            placed += ClusterIsland(
                clusterIndex = clusterIndex,
                stableKey = keys.first,
                label = "",
                imageCount = members.size,
                centerX = position.first,
                centerY = position.second,
                radius = radius,
            )
        }
        if (placed.size != entries.size) return gridFallback(entries, radii, width, height)
        return placed.sortedBy { it.stableKey }
    }

    private fun canPlace(
        placed: List<ClusterIsland>,
        x: Float,
        y: Float,
        radius: Float,
        width: Float,
        height: Float,
    ): Boolean {
        if (!x.isFinite() || !y.isFinite() || x - radius < 0f || y - radius < 0f ||
            x + radius > width || y + radius > height
        ) return false
        return placed.all { island ->
            kotlin.math.hypot(x - island.centerX, y - island.centerY) >
                radius + island.radius + 1f
        }
    }

    private fun gridFallback(
        entries: List<Triple<Int, List<PhotoVector>, Pair<String, String>>>,
        radii: List<Float>,
        width: Float,
        height: Float,
    ): List<ClusterIsland> {
        val columns = (width / preferredGridCell(entries, radii, width, height))
            .toInt().coerceAtLeast(1).coerceAtMost(entries.size)
        val rows = ceil(entries.size.toDouble() / columns).toInt()
        val cellWidth = width / columns
        val cellHeight = height / rows
        return entries.indices.map { position ->
            val (clusterIndex, members, keys) = entries[position]
            val row = position / columns
            val column = position % columns
            val radius = radii[position].coerceAtMost(
                minOf(cellWidth, cellHeight) * 0.42f,
            ).coerceAtMost(width / 2f).coerceAtMost(height / 2f)
            ClusterIsland(
                clusterIndex = clusterIndex,
                stableKey = keys.first,
                label = "",
                imageCount = members.size,
                centerX = (column + 0.5f) * cellWidth,
                centerY = (row + 0.5f) * cellHeight,
                radius = radius,
            )
        }
    }

    fun hitTest(islands: List<ClusterIsland>, x: Float, y: Float): ClusterIsland? =
        islands.firstOrNull { island ->
            val dx = x - island.centerX
            val dy = y - island.centerY
            dx * dx + dy * dy <= island.radius * island.radius
        }
}

internal class ClusterLandscapeLayoutCache(
    private val clusters: List<PhotoCluster>,
) {
    private var cachedWidth = Float.NaN
    private var cachedHeight = Float.NaN
    private var cachedCellSize = Float.NaN
    private var cachedIslands: List<ClusterIsland> = emptyList()

    fun layout(width: Float, height: Float, preferredCellSize: Float): List<ClusterIsland> {
        if (width != cachedWidth || height != cachedHeight ||
            preferredCellSize != cachedCellSize
        ) {
            cachedIslands = ClusterLandscapeLayout.layout(
                clusters,
                width,
                height,
                preferredCellSize,
            )
            cachedWidth = width
            cachedHeight = height
            cachedCellSize = preferredCellSize
        }
        return cachedIslands
    }
}
