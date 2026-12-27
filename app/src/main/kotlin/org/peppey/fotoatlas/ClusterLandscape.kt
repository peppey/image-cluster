package org.peppey.fotoatlas

import kotlin.math.ceil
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

        val ordered = clusters.mapIndexedNotNull { index, cluster ->
            val memberIds = cluster.members.map(PhotoVector::id).distinct().sorted()
            if (memberIds.isEmpty()) null else {
                val stableKey = memberIds.joinToString("") { "${it.length}:$it;" }
                val stableOrderKey = cluster.center.joinToString(",") { java.lang.Float.toHexString(it) }
                Triple(index, memberIds, stableKey to stableOrderKey)
            }
        }.sortedWith(compareBy({ it.third.first }, { it.third.second }))
        if (ordered.isEmpty()) return emptyList()

        val columns = (width / preferredCellSize).toInt().coerceAtLeast(1).coerceAtMost(ordered.size)
        val rows = ceil(ordered.size.toDouble() / columns).toInt()
        val cellWidth = width / columns
        val cellHeight = height / rows
        val maxCount = ordered.maxOf { it.second.size }

        return ordered.mapIndexed { position, (clusterIndex, members, keys) ->
            val row = position / columns
            val column = position % columns
            val countScale = sqrt(members.size.toFloat() / maxCount)
            val radius = minOf(cellWidth, cellHeight) * (0.32f + 0.06f * countScale)
            ClusterIsland(
                clusterIndex = clusterIndex,
                stableKey = keys.first,
                label = "Gruppe ${position + 1}",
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
