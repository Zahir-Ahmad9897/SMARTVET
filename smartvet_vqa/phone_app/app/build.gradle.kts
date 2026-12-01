plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}
android {
    namespace = "org.smartvet.app"
    compileSdk = 35
    ndkVersion = "29.0.13113456"                         // same NDK as llama.cpp examples/llama.android
    defaultConfig {
        applicationId = "org.smartvet.app"
        minSdk = 28
        targetSdk = 35
        // CI sets -Pvc=<100 + run number> -Pvn=0.7.<run>: every build has a higher number, so "Check for update" can compare
        versionCode = (project.findProperty("vc") as String?)?.toInt() ?: 6
        versionName = (project.findProperty("vn") as String?) ?: "0.7-local"
        ndk { abiFilters += listOf("arm64-v8a") }       // 64-bit ARM phones only (Redmi 12C); keeps the APK small
        externalNativeBuild {
            cmake {
                // llama.cpp: CPU backend built for several ARM levels, the best one is loaded at run time
                arguments += listOf("-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=ON", "-DLLAMA_BUILD_COMMON=ON",
                    "-DLLAMA_BUILD_APP=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_TOOLS=OFF",
                    "-DLLAMA_BUILD_SERVER=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_CURL=OFF",
                    "-DGGML_NATIVE=OFF", "-DGGML_BACKEND_DL=ON", "-DGGML_CPU_ALL_VARIANTS=ON", "-DGGML_LLAMAFILE=OFF")
            }
        }
    }
    // One permanent key (GitHub secret, backup in phone_app/signing/, never committed): updates install over the old app.
    signingConfigs {
        getByName("debug") {
            System.getenv("SIGNING_KEYSTORE")?.takeIf { it.isNotEmpty() }?.let { ks ->
                storeFile = file(ks); storeType = "pkcs12"; keyAlias = "smartvet"
                storePassword = System.getenv("SIGNING_PASSWORD"); keyPassword = System.getenv("SIGNING_PASSWORD")
            }
        }
    }
    externalNativeBuild { cmake { path("src/main/cpp/CMakeLists.txt"); version = "3.31.6" } }
    packaging { jniLibs { useLegacyPackaging = true } }   // libs on disk: llama.cpp loads its CPU variant from nativeLibraryDir
    compileOptions { sourceCompatibility = JavaVersion.VERSION_17; targetCompatibility = JavaVersion.VERSION_17 }
    kotlinOptions { jvmTarget = "17" }
    androidResources { noCompress += listOf("onnx") }
}
dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")
    implementation("androidx.core:core:1.13.1")                  // FileProvider (camera photo)
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303")                 // real org.json for JVM unit tests
}
