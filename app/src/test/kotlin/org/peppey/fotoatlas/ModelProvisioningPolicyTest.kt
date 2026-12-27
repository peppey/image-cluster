package org.peppey.fotoatlas

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelProvisioningPolicyTest {
    private val syntheticDigest = "7c6d6f4f6c3d82f0".repeat(4)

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
            ModelProvisioningPolicy.verifyStorageAndCancellation(
                512L,
                256L,
                cancellationRequested = false,
                limits,
            ),
        )
        assertFalse(
            ModelProvisioningPolicy.verifyStorageAndCancellation(
                512L,
                4096L,
                cancellationRequested = false,
                limits,
            ),
        )
        assertFalse(
            ModelProvisioningPolicy.verifyStorageAndCancellation(
                512L,
                1024L,
                cancellationRequested = true,
                limits,
            ),
        )
        assertTrue(
            ModelProvisioningPolicy.verifyStorageAndCancellation(
                512L,
                1024L,
                cancellationRequested = false,
                limits,
            ),
        )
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
