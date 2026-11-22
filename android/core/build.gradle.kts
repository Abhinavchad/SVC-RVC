// Pure-Kotlin RVC pipeline (no Android APIs): used by the Android app and by the PC test CLI.
plugins {
    id("org.jetbrains.kotlin.jvm")
}

java {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
}
kotlin {
    compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) }
}

dependencies {
    // Same Java API as com.microsoft.onnxruntime:onnxruntime-android (used by :app).
    compileOnly("com.microsoft.onnxruntime:onnxruntime:1.18.0")
    testImplementation(kotlin("test"))
    testImplementation("com.microsoft.onnxruntime:onnxruntime:1.18.0")
}

tasks.test { useJUnitPlatform() }
