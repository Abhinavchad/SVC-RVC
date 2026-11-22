// Desktop test runner for the Kotlin pipeline: ./gradlew :cli:run --args="..."
plugins {
    id("org.jetbrains.kotlin.jvm")
    application
}

java {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
}
kotlin {
    compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) }
}

dependencies {
    implementation(project(":core"))
    implementation("com.microsoft.onnxruntime:onnxruntime:1.18.0")
}

application {
    mainClass.set("com.svcrvc.cli.MainKt")
    applicationDefaultJvmArgs = listOf("-Xmx4g")
}

tasks.named<JavaExec>("run") {
    workingDir = rootProject.projectDir.parentFile   // repo root, so relative paths like exports/int8 work
}
