plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}
android {
    namespace = "org.smartvet.phonetest"
    compileSdk = 35
    defaultConfig {
        applicationId = "org.smartvet.phonetest"
        minSdk = 24
        targetSdk = 35
        versionCode = 1
        versionName = "1.0"
        ndk { abiFilters += listOf("arm64-v8a") }       // 64-bit ARM phones only (Redmi 12C); keeps the APK small
    }
    compileOptions { sourceCompatibility = JavaVersion.VERSION_17; targetCompatibility = JavaVersion.VERSION_17 }
    kotlinOptions { jvmTarget = "17" }
}
dependencies { implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0") }
