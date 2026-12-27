package org.peppey.fotoatlas

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotSame
import org.junit.Assert.assertSame
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ClusterLandscapeLayoutTest {
    @Test
    fun layoutIsStableAcrossInputOrderAndFittedWithoutOverlaps() {
        val clusters = listOf(
            cluster("group-z", 12),
            cluster("group-a", 3),
            cluster("group-m", 7),
            cluster("group-q", 2),
        )

        val layout = ClusterLandscapeLayout.layout(clusters, 480f, 360f)
        val shuffled = ClusterLandscapeLayout.layout(clusters.reversed(), 480f, 360f)

        assertEquals(layout.map(ClusterIsland::stableKey), shuffled.map(ClusterIsland::stableKey))
        assertEquals(layout.map(ClusterIsland::centerX), shuffled.map(ClusterIsland::centerX))
        assertEquals(layout.map(ClusterIsland::centerY), shuffled.map(ClusterIsland::centerY))
        layout.forEach { island ->
            assertTrue(island.centerX - island.radius >= 0f)
            assertTrue(island.centerY - island.radius >= 0f)
            assertTrue(island.centerX + island.radius <= 480f)
            assertTrue(island.centerY + island.radius <= 360f)
        }
        layout.indices.forEach { left ->
            for (right in left + 1 until layout.size) {
                val a = layout[left]
                val b = layout[right]
                val distance = kotlin.math.hypot(a.centerX - b.centerX, a.centerY - b.centerY)
                assertTrue(distance > a.radius + b.radius)
            }
        }
    }

    @Test
    fun hitTestOpensOnlyAnIslandAndHandlesViewportEdges() {
        val layout = ClusterLandscapeLayout.layout(listOf(cluster("only", 4)), 320f, 240f)
        val island = layout.single()

        assertEquals(island, ClusterLandscapeLayout.hitTest(layout, island.centerX, island.centerY))
        assertEquals(island, ClusterLandscapeLayout.hitTest(
            layout,
            island.centerX + island.radius,
            island.centerY,
        ))
        assertNull(ClusterLandscapeLayout.hitTest(layout, 0f, 0f))
        assertNull(ClusterLandscapeLayout.hitTest(layout, -1f, island.centerY))
        assertNull(ClusterLandscapeLayout.hitTest(layout, 321f, island.centerY))
    }

    @Test
    fun emptySingleClusterAndLargeCollectionAreSafe() {
        assertTrue(ClusterLandscapeLayout.layout(emptyList(), 320f, 240f).isEmpty())
        assertTrue(ClusterLandscapeLayout.layout(listOf(cluster("one", 1)), 0f, 240f).isEmpty())
        assertTrue(ClusterLandscapeLayout.layout(listOf(cluster("nan", 1)), Float.NaN, 240f).isEmpty())
        assertTrue(ClusterLandscapeLayout.layout(listOf(cluster("infinite", 1)), 320f, Float.POSITIVE_INFINITY).isEmpty())

        val single = ClusterLandscapeLayout.layout(listOf(cluster("single", 1)), 320f, 240f)
        assertEquals(1, single.size)
        assertEquals("Gruppe 1", single.single().label)
        assertEquals(1, single.single().imageCount)

        val many = (0 until 200).map { cluster("id-$it", (it % 9) + 2) }
        val layout = ClusterLandscapeLayout.layout(many, 360f, 7200f)
        assertEquals(200, layout.size)
        assertTrue(layout.all { it.radius > 0f && it.radius < 112f / 2f })
    }

    @Test
    fun duplicateMembershipsUseCenterTieBreakForStablePlacement() {
        val first = cluster("same", 2).copy(center = floatArrayOf(0f, 1f))
        val second = cluster("same", 2).copy(center = floatArrayOf(1f, 0f))
        val forwardClusters = listOf(first, second)
        val reverseClusters = listOf(second, first)

        val forward = ClusterLandscapeLayout.layout(forwardClusters, 360f, 300f)
            .map { forwardClusters[it.clusterIndex].center.toList() }
        val reverse = ClusterLandscapeLayout.layout(reverseClusters, 360f, 300f)
            .map { reverseClusters[it.clusterIndex].center.toList() }

        assertEquals(forward, reverse)
    }

    @Test
    fun connectedComponentMembershipRemainsUnchangedAndSingletonsStayOutliers() {
        val vectors = listOf(
            PhotoVector("cluster-a", floatArrayOf(1f, 0f)),
            PhotoVector("cluster-b", floatArrayOf(0.99f, 0.01f)),
            PhotoVector("outlier", floatArrayOf(0f, 1f)),
        )
        val clusters = VectorMath.cluster(vectors)

        assertEquals(listOf(listOf("cluster-a", "cluster-b")),
            clusters.map { it.members.map(PhotoVector::id) })
        val clusteredIds = clusters.flatMap { it.members }.map(PhotoVector::id).toSet()
        assertEquals(setOf("outlier"), vectors.map(PhotoVector::id).toSet() - clusteredIds)
        assertEquals(1, ClusterLandscapeLayout.layout(clusters, 360f, 320f).size)
    }

    @Test
    fun cosineNeighborsProjectCloserAndInvalidCentersUseGridFallback() {
        val leftNear = cluster("aa-1", 3).copy(center = floatArrayOf(1f, 0f))
        val rightNear = cluster("bb-1", 3).copy(center = floatArrayOf(-1f, 0f))
        val leftMid = cluster("cc-1", 3).copy(center = floatArrayOf(0.99f, 0.1f))
        val rightMid = cluster("dd-1", 3).copy(center = floatArrayOf(-0.99f, 0.1f))
        val layout = ClusterLandscapeLayout.layout(
            listOf(leftNear, rightNear, leftMid, rightMid),
            600f,
            360f,
            112f,
        )

        fun distance(leftId: String, rightId: String): Float {
            val a = layout.first { it.stableKey.contains(leftId) }
            val b = layout.first { it.stableKey.contains(rightId) }
            return kotlin.math.hypot(a.centerX - b.centerX, a.centerY - b.centerY)
        }
        val cosineNeighborDistance = distance("aa-1", "cc-1") +
            distance("bb-1", "dd-1")
        val dissimilarDistance = distance("aa-1", "bb-1") +
            distance("cc-1", "dd-1")
        assertTrue("cosine-near islands should be closer than dissimilar islands",
            cosineNeighborDistance < dissimilarDistance)
        assertTrue("island radius must remain within viewport scale",
            layout.all { it.radius in 10f..100f })
        assertTrue(layout.all { it.centerX.isFinite() && it.centerY.isFinite() && it.radius.isFinite() })

        val reversed = ClusterLandscapeLayout.layout(
            listOf(rightMid, leftMid, rightNear, leftNear),
            600f,
            360f,
            112f,
        )
        assertEquals(layout.map(ClusterIsland::stableKey), reversed.map(ClusterIsland::stableKey))
        assertEquals(layout.map(ClusterIsland::centerX), reversed.map(ClusterIsland::centerX))
        assertEquals(layout.map(ClusterIsland::centerY), reversed.map(ClusterIsland::centerY))

        val invalid = cluster("invalid", 2).copy(center = floatArrayOf(Float.NaN, 0f))
        val zero = cluster("zero", 2).copy(center = floatArrayOf(0f, 0f))
        val fallback = ClusterLandscapeLayout.layout(
            listOf(invalid, zero, cluster("same-a", 2), cluster("same-b", 2)),
            480f,
            360f,
        )
        assertEquals(4, fallback.size)
        assertTrue(fallback.all { it.centerX.isFinite() && it.centerY.isFinite() })
        fallback.indices.forEach { left ->
            for (right in left + 1 until fallback.size) {
                val a = fallback[left]
                val b = fallback[right]
                assertTrue(kotlin.math.hypot(a.centerX - b.centerX, a.centerY - b.centerY) >
                    a.radius + b.radius)
            }
        }
    }

    @Test
    fun identicalAndDenseDegenerateLayoutsRemainFiniteAndNonOverlapping() {
        val identical = (0 until 25).map {
            cluster("identical-$it", (it % 5) + 2).copy(
                center = floatArrayOf(1f, 0f),
            )
        }
        val layout = ClusterLandscapeLayout.layout(identical, 480f, 1200f)
        assertEquals(25, layout.size)
        assertTrue(layout.all { it.centerX.isFinite() && it.centerY.isFinite() && it.radius > 0f })
        layout.indices.forEach { left ->
            for (right in left + 1 until layout.size) {
                val a = layout[left]
                val b = layout[right]
                assertTrue(kotlin.math.hypot(a.centerX - b.centerX, a.centerY - b.centerY) >
                    a.radius + b.radius)
            }
        }

        val degenerate = listOf(
            cluster("empty-center-a", 2).copy(center = floatArrayOf()),
            cluster("empty-center-b", 2).copy(center = floatArrayOf()),
        )
        val degenerateLayout = ClusterLandscapeLayout.layout(degenerate, 320f, 240f)
        assertEquals(2, degenerateLayout.size)
    }

    @Test
    fun threeWayCosineLayoutDoesNotDependOnAllOnesPowerSeed() {
        val clusters = listOf(
            cluster("axis-a", 3).copy(center = floatArrayOf(1f, 0f)),
            cluster("axis-b", 3).copy(center = floatArrayOf(-0.5f, 0.8660254f)),
            cluster("axis-c", 3).copy(center = floatArrayOf(-0.5f, -0.8660254f)),
        )
        val layout = ClusterLandscapeLayout.layout(clusters, 480f, 360f)
        assertEquals(3, layout.size)
        assertTrue(layout.all { it.centerX.isFinite() && it.centerY.isFinite() })
        layout.indices.forEach { left ->
            for (right in left + 1 until layout.size) {
                val a = layout[left]
                val b = layout[right]
                assertTrue(kotlin.math.hypot(a.centerX - b.centerX, a.centerY - b.centerY) >
                    a.radius + b.radius)
            }
        }
    }

    @Test
    fun layoutCacheReusesIslandsUntilViewportOrCellSizeChanges() {
        val cache = ClusterLandscapeLayoutCache(
            listOf(
                cluster("aa-1", 2).copy(center = floatArrayOf(1f, 0f)),
                cluster("bb-1", 2).copy(center = floatArrayOf(0f, 1f)),
            ),
        )
        val first = cache.layout(360f, 300f, 112f)
        assertSame(first, cache.layout(360f, 300f, 112f))
        assertNotSame(first, cache.layout(400f, 300f, 112f))
        val resized = cache.layout(400f, 300f, 112f)
        assertSame(resized, cache.layout(400f, 300f, 112f))
        assertNotSame(resized, cache.layout(400f, 300f, 96f))
    }

    private fun cluster(prefix: String, count: Int) = PhotoCluster(
        id = prefix.hashCode(),
        members = (0 until count).map { PhotoVector("$prefix-$it", floatArrayOf(1f, 0f)) },
        center = floatArrayOf(1f, 0f),
    )
}
