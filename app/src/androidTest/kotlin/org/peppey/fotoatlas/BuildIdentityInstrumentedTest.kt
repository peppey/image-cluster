package org.peppey.fotoatlas

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class BuildIdentityInstrumentedTest {
    @Suppress("DEPRECATION")
    @Test
    fun installedPackageUsesItsOwnIdentityAndPrivateData() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val info = context.packageManager.getPackageInfo(context.packageName, 0)
        val expectedLabel = if (BuildConfig.BUILD_TYPE == "privateDebug") "Fotoatlas Test" else "Fotoatlas"
        assertEquals(BuildConfig.APPLICATION_ID, context.packageName)
        assertEquals(expectedLabel, context.applicationInfo.loadLabel(context.packageManager).toString())
        assertNull(info.sharedUserId)
        assertEquals(context.packageName, context.applicationInfo.packageName)
        assertEquals(context.applicationInfo.dataDir, context.dataDir.absolutePath)
        assertFalse(BuildConfig.REAL_MODEL_PROVISIONING_ENABLED)
    }
}
