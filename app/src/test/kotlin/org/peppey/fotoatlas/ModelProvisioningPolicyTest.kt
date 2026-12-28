package org.peppey.fotoatlas

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.security.MessageDigest
import java.util.Base64

class ModelProvisioningPolicyTest {
    private val syntheticDigest = "03b199ebb9cf529c093ea13b94e39db822518e44bbc5c6db32d17fd26f925d87"
    private val fixtureBytes = Base64.getDecoder().decode(SYNTHETIC_IMAGE_MODEL)

    @Test
    fun pinnedSyntheticFixtureDigestRejectsChangedBytes() {
        fun digest(bytes: ByteArray) = MessageDigest.getInstance("SHA-256")
            .digest(bytes).joinToString("") { "%02x".format(it) }
        val actualDigest = digest(fixtureBytes)
        assertEquals(syntheticDigest, actualDigest)
        fun evaluateFixture(hash: String) = ModelProvisioningPolicy.evaluate(
            testApproval(), hash, "fotoatlas.synthetic.test.v1", "b".repeat(64), true, true,
        )
        assertEquals(ModelProvisioningDecision.APPROVED_SYNTHETIC_TEST_ONLY, evaluateFixture(actualDigest))
        val changed = fixtureBytes.copyOf().apply { this[0] = (this[0].toInt() xor 1).toByte() }
        assertEquals(ModelProvisioningDecision.REJECTED, evaluateFixture(digest(changed)))
    }

    @Test
    fun realProvisioningIsDisabledByDefaultAndSyntheticCannotBecomeReal() {
        val approval = testApproval()
        assertEquals(
            ModelProvisioningDecision.DISABLED,
            ModelProvisioningPolicy.evaluate(
                approval,
                syntheticDigest,
                "fotoatlas.synthetic.test.v1",
                "b".repeat(64),
                syntheticFixture = true,
                realProvisioningEnabled = false,
            ),
        )
        assertEquals(
            ModelProvisioningDecision.APPROVED_SYNTHETIC_TEST_ONLY,
            ModelProvisioningPolicy.evaluate(
                approval,
                syntheticDigest,
                "fotoatlas.synthetic.test.v1",
                "b".repeat(64),
                syntheticFixture = true,
                realProvisioningEnabled = true,
            ),
        )
    }

    @Test
    fun changedBundleMissingApprovalAndMismatchAreRejected() {
        val approval = testApproval()
        assertEquals(
            ModelProvisioningDecision.REJECTED,
            ModelProvisioningPolicy.evaluate(
                approval,
                "c".repeat(64),
                "fotoatlas.synthetic.test.v1",
                "b".repeat(64),
                true,
                true,
            ),
        )
        assertEquals(
            ModelProvisioningDecision.REJECTED,
            ModelProvisioningPolicy.evaluate(
                null,
                syntheticDigest,
                "fotoatlas.synthetic.test.v1",
                "b".repeat(64),
                true,
                true,
            ),
        )
        assertEquals(
            ModelProvisioningDecision.REJECTED,
            ModelProvisioningPolicy.evaluate(
                approval.copy(profileIdentity = "wrong-profile"),
                syntheticDigest,
                "fotoatlas.synthetic.test.v1",
                "b".repeat(64),
                true,
                true,
            ),
        )
    }

    @Test
    fun cancellationLowStorageAndOversizedPackageFailClosed() {
        val limits = ModelProvisioningLimits(
            maxBundleBytes = 1024L,
            maxUnpackedBytes = 2048L,
        )
        assertFalse(
            ModelProvisioningPolicy.verifyStorageAndCancellation(512L, 1024L, 1535L, false, limits),
        )
        assertFalse(
            ModelProvisioningPolicy.verifyStorageAndCancellation(512L, 2049L, 4096L, false, limits),
        )
        assertFalse(
            ModelProvisioningPolicy.verifyStorageAndCancellation(512L, 1024L, 4096L, true, limits),
        )
        assertTrue(
            ModelProvisioningPolicy.verifyStorageAndCancellation(512L, 1024L, 4096L, false, limits),
        )
        assertTrue(ModelProvisioningPolicy.verifyStorageAndCancellation(512L, 1024L, 1536L, false, limits))
        assertFalse(ModelProvisioningPolicy.verifyStorageAndCancellation(1025L, 1L, 4096L, false, limits))
        assertFalse(ModelProvisioningPolicy.verifyStorageAndCancellation(1L, 0L, 4096L, false, limits))
        val extreme = ModelProvisioningLimits(Long.MAX_VALUE, Long.MAX_VALUE)
        assertFalse(ModelProvisioningPolicy.verifyStorageAndCancellation(Long.MAX_VALUE, 1L, Long.MAX_VALUE, false, extreme))
    }

    @Test
    fun realApprovalKindCannotBeReachedBySyntheticFixture() {
        val approval = testApproval().copy(approvalKind = "release-authority-real-model")
        val decision = ModelProvisioningPolicy.evaluate(
            approval,
            syntheticDigest,
            "fotoatlas.synthetic.test.v1",
            "b".repeat(64),
            syntheticFixture = true,
            realProvisioningEnabled = true,
        )
        assertEquals(ModelProvisioningDecision.REJECTED, decision)
        assertTrue(decision != ModelProvisioningDecision.APPROVED_REAL_MODEL)
    }

    @Test
    fun realApprovalRequiresReleaseAuthorityAndSyntheticAuthorityIsRejected() {
        val real = ModelProvisioningApproval(
            authorityId = "separate-release-authority",
            approvalKind = "release-authority-real-model",
            bundleSha256 = "d".repeat(64),
            profileIdentity = "open_clip:ViT-B-32:laion2b_s34b_b79k",
            checkpointSha256 = "ac4f8c4b88af6d963118cbf40ad93176d092abbedfcb752601ae1866352656e6",
        )
        assertEquals(
            ModelProvisioningDecision.REJECTED,
            ModelProvisioningPolicy.evaluate(
                real,
                "d".repeat(64),
                "open_clip:ViT-B-32:laion2b_s34b_b79k",
                "ac4f8c4b88af6d963118cbf40ad93176d092abbedfcb752601ae1866352656e6",
                syntheticFixture = false,
                realProvisioningEnabled = true,
            ),
        )
        assertEquals(
            ModelProvisioningDecision.REJECTED,
            ModelProvisioningPolicy.evaluate(
                testApproval(),
                syntheticDigest,
                "fotoatlas.synthetic.test.v1",
                "b".repeat(64),
                syntheticFixture = false,
                realProvisioningEnabled = true,
            ),
        )
    }

    private fun testApproval() = ModelProvisioningApproval(
        authorityId = "fotoatlas-synthetic-test-authority",
        approvalKind = "synthetic-test-only",
        bundleSha256 = syntheticDigest,
        profileIdentity = "fotoatlas.synthetic.test.v1",
        checkpointSha256 = "b".repeat(64),
    )
}
