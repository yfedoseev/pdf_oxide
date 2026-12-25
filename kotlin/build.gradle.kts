// pdf_oxide — Kotlin/JVM bindings (desktop JVM; Android is not supported yet).
//
// Thin idiomatic facade over the mature `fyi.oxide:pdf-oxide` Java binding
// (which owns the single JNI native bridge via the `pdf_oxide_jni` crate). This
// module adds ZERO native code: it depends on the Java artifact and layers
// Kotlin sugar (Optional -> nullable, AutoCloseable `use`, fluent helpers).
// The JNI library is loaded by the Java NativeLoader: downloaded from the
// release of its version and checked against the digest in the Java jar, or
// taken from a classifier jar, or the `-Dfyi.oxide.pdf.lib.path=<file>` /
// `-Dfyi.oxide.pdf.use.systemlib=true` overrides.
plugins {
    kotlin("jvm") version "2.5.0"
    `java-library`
    id("io.gitlab.arturbosch.detekt") version "1.23.8"
    // Publishing to Maven Central via the post-OSSRH Sonatype Central Portal
    // (mirrors the Java binding's central-publishing-maven-plugin setup).
    id("com.vanniktech.maven.publish") version "0.37.0"
}

group = "fyi.oxide"
version = "0.3.82"

repositories {
    // mavenLocal first so a freshly `mvn install`-ed Java artifact (dev/CI)
    // wins over the released one of the same version — the Kotlin binding
    // wraps the Java classes, which advance in lockstep with the JNI bridge.
    mavenLocal()
    mavenCentral()
}

// Static analysis. detekt 1.23.x runs on its own bundled Kotlin analyzer
// (independent of the project's Kotlin), so K2 compatibility is a
// non-issue here. Type-resolution rules are off (no classpath wiring needed);
// the default rule set covers complexity/style/potential-bugs.
detekt {
    source.setFrom("src/main/kotlin", "src/test/kotlin")
    config.setFrom("detekt.yml")
    buildUponDefaultConfig = true
    ignoreFailures = false
}

dependencies {
    // The Java binding owns the JNI bridge; we re-export its types (api scope)
    // so Kotlin callers `import fyi.oxide.pdf.*` and get them transitively.
    api("fyi.oxide:pdf-oxide:0.3.82")
    testImplementation(kotlin("test"))
}

kotlin {
    jvmToolchain(17)
    // A Kotlin compiler reads libraries of its own version and of the next
    // one: the jar stays usable with 2.3, and brings no newer standard library.
    coreLibrariesVersion = "2.4.21"
    compilerOptions {
        languageVersion = org.jetbrains.kotlin.gradle.dsl.KotlinVersion.KOTLIN_2_4
        apiVersion = org.jetbrains.kotlin.gradle.dsl.KotlinVersion.KOTLIN_2_4
    }
}

// Resolve the JNI cdylib (built from the `pdf_oxide_jni` crate) for the Java
// NativeLoader. Override with -DPDF_OXIDE_JNI_LIB=<full path to the .so/.dylib>.
fun jniLibPath(): String =
    System.getProperty("PDF_OXIDE_JNI_LIB")
        ?: System.getenv("PDF_OXIDE_JNI_LIB")
        ?: "${rootDir}/../target/release/libpdf_oxide_jni.so"

// Both license texts travel inside the jar: MIT and Apache-2.0 require the
// notice to accompany every copy.
tasks.jar {
    from(rootDir.parentFile) {
        include("LICENSE-MIT", "LICENSE-APACHE")
        into("META-INF")
    }
}

tasks.test {
    useJUnitPlatform()
    systemProperty("fyi.oxide.pdf.lib.path", jniLibPath())
    testLogging { events("passed", "failed", "skipped") }
}

// Maven Central publishing (Sonatype Central Portal). Credentials + signing key
// come from CI env (ORG_GRADLE_PROJECT_mavenCentralUsername / *Password /
// signingInMemoryKey / *Password), same secrets family as the Java binding.
// GPG-signs all publications. The plugin has no host argument any more: after
// OSSRH there is only the Central Portal, which `publishToMavenCentral()`
// targets.
//
// `automaticRelease = true` publishes the way the Java binding does
// (`<autoPublish>true</autoPublish>` in java/pom.xml) and every other registry
// this project publishes to: the release gate is the tag. With `false` the tag
// job left the deployment VALIDATED in the Portal for a manual Publish click,
// and the Kotlin artifact never reached Central.
mavenPublishing {
    publishToMavenCentral(automaticRelease = true)
    signAllPublications()
    coordinates("fyi.oxide", "pdf-oxide-kotlin", version.toString())
    pom {
        name.set("pdf_oxide Kotlin bindings")
        description.set("The fastest Kotlin/JVM PDF library — median 0.8 ms per document and 5× faster than the industry leaders on 3,830 conformance and regression PDFs, all of which pass. Text extraction, Markdown/HTML conversion, and PDF creation over the pdf_oxide Rust core via JNI.")
        url.set("https://github.com/yfedoseev/pdf_oxide")
        licenses {
            license {
                name.set("MIT")
                url.set("https://opensource.org/licenses/MIT")
            }
            license {
                name.set("Apache-2.0")
                url.set("https://www.apache.org/licenses/LICENSE-2.0")
            }
        }
        developers {
            developer {
                id.set("yfedoseev")
                name.set("Yury Fedoseev")
                email.set("yfedoseev@gmail.com")
            }
        }
        scm {
            url.set("https://github.com/yfedoseev/pdf_oxide")
            connection.set("scm:git:https://github.com/yfedoseev/pdf_oxide.git")
            developerConnection.set("scm:git:ssh://git@github.com/yfedoseev/pdf_oxide.git")
        }
    }
}

// `./gradlew runExample` — runs the smoke example with the cdylib on the path.
tasks.register<JavaExec>("runExample") {
    group = "application"
    mainClass.set("examples.BasicExtractionKt")
    classpath = sourceSets.main.get().runtimeClasspath
    systemProperty("fyi.oxide.pdf.lib.path", jniLibPath())
}

// Shared-scenario regression examples (html / words / tables). Each asserts and
// prints its "<NAME> OK" line; CI greps for that line and fails on non-zero exit.
fun registerExample(taskName: String, main: String) {
    tasks.register<JavaExec>(taskName) {
        group = "application"
        mainClass.set(main)
        classpath = sourceSets.main.get().runtimeClasspath
        systemProperty("fyi.oxide.pdf.lib.path", jniLibPath())
    }
}
registerExample("runHtmlExample", "examples.HtmlExtractionKt")
registerExample("runWordsExample", "examples.WordsGeometryKt")
registerExample("runTablesExample", "examples.TablesExtractionKt")
