package org.peppey.fotoatlas

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Test

class BuildIdentityTest {
    @Test
    fun applicationIdentityAndModelGateMatchBuildType() {
        val expectedId = when (BuildConfig.BUILD_TYPE) {
            "debug", "release" -> "org.peppey.fotoatlas"
            "privateDebug" -> "org.peppey.fotoatlas.privatetest"
            else -> error("Unexpected build type: ${BuildConfig.BUILD_TYPE}")
        }
        assertEquals(expectedId, BuildConfig.APPLICATION_ID)
        assertFalse(BuildConfig.REAL_MODEL_PROVISIONING_ENABLED)
    }
}
