package org.peppey.fotoatlas

internal data class ModelProvisioningApproval(
    val authorityId: String,
    val approvalKind: String,
    val bundleSha256: String,
    val profileIdentity: String,
    val checkpointSha256: String,
)

internal data class ModelProvisioningLimits(
    val maxBundleBytes: Long = 1024L * 1024 * 1024,
    val maxUnpackedBytes: Long = 1025L * 1024 * 1024,
)

internal enum class ModelProvisioningDecision {
    DISABLED,
    APPROVED_SYNTHETIC_TEST_ONLY,
    APPROVED_REAL_MODEL,
    REJECTED,
}

internal object ModelProvisioningPolicy {
    const val REAL_PROVISIONING_DISABLED = "disabled-no-release-authority"

    fun evaluate(
        approval: ModelProvisioningApproval?,
        actualBundleSha256: String,
        profileIdentity: String,
        checkpointSha256: String,
        syntheticFixture: Boolean,
        realProvisioningEnabled: Boolean,
    ): ModelProvisioningDecision {
        if (!realProvisioningEnabled) return ModelProvisioningDecision.DISABLED
        val current = approval ?: return ModelProvisioningDecision.REJECTED
        if (current.authorityId.isBlank() ||
            current.approvalKind.isBlank() ||
            !current.bundleSha256.matches(Regex("[0-9a-f]{64}")) ||
            current.bundleSha256 != actualBundleSha256.lowercase() ||
            current.profileIdentity != profileIdentity ||
            current.checkpointSha256 != checkpointSha256
        ) return ModelProvisioningDecision.REJECTED
        if (syntheticFixture) {
            return if (current.authorityId == "fotoatlas-synthetic-test-authority" &&
                current.approvalKind == "synthetic-test-only" &&
                profileIdentity == "fotoatlas.synthetic.test.v1" &&
                checkpointSha256 == "b".repeat(64)
            ) ModelProvisioningDecision.APPROVED_SYNTHETIC_TEST_ONLY
            else ModelProvisioningDecision.REJECTED
        }
        return ModelProvisioningDecision.REJECTED
    }

    fun verifyStorageAndCancellation(
        bundleBytes: Long,
        unpackedBytes: Long,
        availableBytes: Long,
        cancellationRequested: Boolean,
        limits: ModelProvisioningLimits = ModelProvisioningLimits(),
    ): Boolean =
        !cancellationRequested &&
            bundleBytes in 1..limits.maxBundleBytes &&
            unpackedBytes in 1..limits.maxUnpackedBytes &&
            availableBytes >= bundleBytes &&
            unpackedBytes <= availableBytes - bundleBytes
}
