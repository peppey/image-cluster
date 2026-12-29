plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

// Default: no real model is provisioned or bundled.
// These separately named properties are an interface only. This code intentionally
// rejects both when present because no release authority is configured in this PR.
val privateBundleSource = providers.gradleProperty("fotoatlas.private.bundleSource").orNull
val privateReleaseApproval = providers.gradleProperty("fotoatlas.private.releaseApproval").orNull
require((privateBundleSource == null) == (privateReleaseApproval == null)) {
    "Private bundle and release approval must be supplied together"
}
if (privateBundleSource != null) {
    throw GradleException(
        "Real model provisioning is disabled: no release-authority approval is configured"
    )
}

android {
    namespace = "org.peppey.fotoatlas"
    compileSdk = 35

    defaultConfig {
        applicationId = "org.peppey.fotoatlas"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        buildConfigField("boolean", "REAL_MODEL_PROVISIONING_ENABLED", "false")
    }

    buildTypes {
        create("privateDebug") {
            initWith(getByName("debug"))
            applicationIdSuffix = ".privatetest"
            matchingFallbacks += listOf("debug")
        }
    }

    buildFeatures {
        buildConfig = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    testOptions {
        unitTests.isReturnDefaultValues = true
    }
}

dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
    implementation("com.hierynomus:smbj:0.15.0")
    testImplementation("junit:junit:4.13.2")
    testImplementation("com.microsoft.onnxruntime:onnxruntime:1.20.0")
    testImplementation("org.json:json:20250517")
    androidTestImplementation("androidx.test:runner:1.6.2")
    androidTestImplementation("androidx.test:core:1.6.1")
    androidTestImplementation("androidx.test.ext:junit:1.2.1")
    androidTestImplementation("junit:junit:4.13.2")
}
