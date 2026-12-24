// pdf_oxide — Scala 3 bindings: a thin idiomatic facade over the
// `fyi.oxide:pdf-oxide` Java binding (which owns the single JNI native bridge).
// No native code here — depend on the Java artifact and add Scala sugar
// (Optional -> Option, java.util.List -> Seq, Using on AutoCloseable handles).
ThisBuild / organization := "fyi.oxide"
ThisBuild / organizationName := "PDF Oxide"
ThisBuild / version := "0.3.82"
ThisBuild / scalaVersion := "3.3.9"

// scalafix needs SemanticDB. On Scala 3 it's emitted by the compiler itself
// (sbt-scalafix wires `-Xsemanticdb` via semanticdbEnabled); no extra compiler
// plugin/version pin is required as it is on Scala 2.
ThisBuild / semanticdbEnabled := true

// Maven Central publishing through the Sonatype Central Portal (mirrors the
// Java binding): sbt-ci-release 1.11+ uses sbt's own Central Portal
// publishing (sbt 1.11+) and sets publishTo itself; credentials and the PGP
// key come from the CI environment (SONATYPE_USERNAME/PASSWORD,
// PGP_SECRET/PGP_PASSPHRASE).
ThisBuild / homepage := Some(url("https://github.com/yfedoseev/pdf_oxide"))
ThisBuild / licenses := Seq(
  "MIT" -> url("https://opensource.org/licenses/MIT"),
  "Apache-2.0" -> url("https://www.apache.org/licenses/LICENSE-2.0")
)
ThisBuild / developers := List(
  Developer(
    "yfedoseev",
    "Yury Fedoseev",
    "yfedoseev@gmail.com",
    url("https://github.com/yfedoseev")
  )
)
ThisBuild / scmInfo := Some(
  ScmInfo(
    url("https://github.com/yfedoseev/pdf_oxide"),
    "scm:git:https://github.com/yfedoseev/pdf_oxide.git"
  )
)

lazy val root = (project in file("."))
  .settings(
    name := "pdf-oxide-scala",
    description :=
      "Idiomatic Scala 3 bindings for pdf_oxide — a thin facade over the fyi.oxide:pdf-oxide Java binding (JNI).",
    resolvers += Resolver.mavenLocal, // resolve the locally-installed Java artifact during dev/CI
    libraryDependencies ++= Seq(
      "fyi.oxide" % "pdf-oxide" % "0.3.82",
      "org.scalatest" %% "scalatest" % "3.2.20" % Test
    ),
    // The Java NativeLoader resolves the JNI cdylib via this property; override
    // with -DPDF_OXIDE_JNI_LIB=<full path to libpdf_oxide_jni.so/.dylib>.
    Test / javaOptions += {
      val so = sys.props.getOrElse(
        "PDF_OXIDE_JNI_LIB",
        sys.env.getOrElse(
          "PDF_OXIDE_JNI_LIB",
          s"${baseDirectory.value}/../target/release/libpdf_oxide_jni.so"
        )
      )
      s"-Dfyi.oxide.pdf.lib.path=$so"
    },
    Test / fork := true,
    // Both license texts travel inside the jar: MIT and Apache-2.0 require
    // the notice to accompany every copy.
    Compile / packageBin / mappings ++= {
      val repo = baseDirectory.value.getParentFile
      Seq("LICENSE-MIT", "LICENSE-APACHE").map(f => (repo / f) -> s"META-INF/$f")
    }
  )
