plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}
android {
    namespace = "org.smartvet.app"
    compileSdk = 35
    defaultConfig {
        applicationId = "org.smartvet.app"
        minSdk = 24
        targetSdk = 35
        versionCode = 2
        versionName = "0.2-phase1"
        ndk { abiFilters += listOf("arm64-v8a") }       // 64-bit ARM phones only (Redmi 12C); keeps the APK small
    }
    compileOptions { sourceCompatibility = JavaVersion.VERSION_17; targetCompatibility = JavaVersion.VERSION_17 }
    kotlinOptions { jvmTarget = "17" }
}
dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")
    implementation("androidx.core:core:1.13.1")                  // FileProvider (camera photo)
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303")                 // real org.json for JVM unit tests
}
