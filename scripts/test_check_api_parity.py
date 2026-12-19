"""The API-parity gate's name keys and base comparison, on synthetic sources.

python3 -m unittest scripts/test_check_api_parity.py
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("check_api_parity", HERE / "check_api_parity.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def names(extractor, files):
    with tempfile.TemporaryDirectory() as tmp:
        saved = gate.ROOT
        gate.ROOT = Path(tmp)
        try:
            for rel, text in files.items():
                path = Path(tmp) / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
            return extractor()
        finally:
            gate.ROOT = saved


class Keys(unittest.TestCase):
    def test_java_overloads_are_kept_apart_by_arity_and_type(self):
        got = names(
            gate.java_methods,
            {
                "java/src/main/java/x/Doc.java": """
public final class Doc {
    public static Doc open(String path) { return null; }
    public static Doc open(String path, String password) { return null; }
    public static final class Page {
        public String text(Map<String, List<Integer>> options) { return ""; }
    }
}
"""
            },
        )
        self.assertEqual(got, {"Doc.open/1", "Doc.open/2", "Page.text/1"})

    def test_csharp_overloads_count_required_parameters(self):
        got = names(
            gate.csharp_methods,
            {
                "csharp/PdfOxide/Doc.cs": """
public sealed class Doc {
    public static Doc Open(string path) => null;
    public static Doc Open(string path, string password) => null;
    public string Text(int page, bool layout = false) => "";
}
"""
            },
        )
        self.assertEqual(got, {"Doc.Open/1", "Doc.Open/2", "Doc.Text/1"})

    def test_kotlin_extension_is_keyed_by_receiver(self):
        got = names(
            gate.kotlin_methods,
            {
                "kotlin/src/main/kotlin/x/Ext.kt": """
fun Annotation.contentsOrNull(): String? = contents().orElse(null)
class Helper {
    fun run(a: Int, b: Int = 2) {}
    private fun hidden() {}
}
"""
            },
        )
        self.assertEqual(got, {"Annotation.contentsOrNull/0", "Helper.run/1"})

    def test_scala_extension_block_is_keyed_by_receiver(self):
        got = names(
            gate.scala_methods,
            {
                "scala/src/main/scala/x/Ext.scala": """
extension (doc: PdfDocument)
  def pagesSeq: Seq[PdfPage] = doc.pages.asScala.toSeq
  def searchSeq(query: String): Seq[SearchMatch] = Seq.empty
extension (page: PdfPage)
  def wordsSeq: Seq[TextWord] = Seq.empty
"""
            },
        )
        self.assertEqual(
            got, {"PdfDocument.pagesSeq/0", "PdfDocument.searchSeq/1", "PdfPage.wordsSeq/0"}
        )

    def test_clojure_is_keyed_by_namespace_and_each_arity(self):
        got = names(
            gate.clojure_methods,
            {
                "clojure/src/pdf_oxide/core.clj": """
(ns pdf-oxide.core)
(defn open ^PdfDocument
  "Open a document."
  ([path] (open path nil))
  ([path ^String password] nil))
(defn page-count [^PdfDocument doc] 1)
(defn render [doc page & {:keys [dpi]}] nil)
(defn- hidden [x] x)
"""
            },
        )
        self.assertEqual(
            got,
            {
                "pdf-oxide.core/open/1",
                "pdf-oxide.core/open/2",
                "pdf-oxide.core/page-count/1",
                "pdf-oxide.core/render/2+",
            },
        )

    def test_clojure_reads_arities_that_start_with_a_return_type_hint(self):
        got = names(
            gate.clojure_methods,
            {
                "clojure/src/pdf_oxide/core.clj": """
(ns pdf-oxide.core)
(defn render
  (^bytes [^PdfDocument doc page] (.render doc (int page)))
  (^bytes [^PdfDocument doc page dpi] (let [x [1 2]] (.render doc (int page) (int dpi)))))
(defn sign-into-field
  "Sign."
  (^bytes [pdf p12 pw field] (sign-into-field pdf p12 pw field nil nil))
  (^bytes [pdf p12 pw field reason location] ([reason] 0)))
"""
            },
        )
        self.assertEqual(
            got,
            {
                "pdf-oxide.core/render/2",
                "pdf-oxide.core/render/3",
                "pdf-oxide.core/sign-into-field/4",
                "pdf-oxide.core/sign-into-field/6",
            },
        )

    def test_swift_is_keyed_by_type_and_required_labels(self):
        got = names(
            gate.swift_methods,
            {
                "swift/Sources/PdfOxide/Doc.swift": """
public final class Document {
    public func text(_ page: Int) -> String { "" }
    public func text(page: Int, layout: Bool = false) -> String { "" }
}
"""
            },
        )
        self.assertEqual(got, {"Document.text(_:)", "Document.text(page:)"})

    def test_objc_is_keyed_by_class_and_whole_selector(self):
        got = names(
            gate.objc_methods,
            {
                "objc/include/POXPdfOxide.h": """
@interface POXDocument : NSObject
+ (nullable instancetype)openPath:(NSString*)path error:(NSError**)error NS_SWIFT_NAME(open(path:));
- (void)close;
@end
"""
            },
        )
        self.assertEqual(got, {"POXDocument.openPath:error:", "POXDocument.close"})

    def test_julia_is_keyed_by_first_argument_type(self):
        got = names(
            gate.julia_methods,
            {
                "julia/src/PdfOxide.jl": """
export page_count, PdfDocument
function page_count(d::PdfDocument)
    1
end
page_count(d::Pdf, strict=false) = 1
"""
            },
        )
        self.assertEqual(got, {"PdfDocument.page_count/1", "Pdf.page_count/1", "PdfDocument"})

    def test_julia_reads_the_formatters_wrapped_layout(self):
        # A long export list wrapped over lines, and a signature with one
        # parameter a line, a keyword section and a trailing comma.
        got = names(
            gate.julia_methods,
            {
                "julia/src/PdfOxide.jl": """
export page_count,
    open_document, # opened from a path
    PdfDocument
function open_document(
    path::AbstractString;
    password::Union{Nothing,AbstractString} = nothing,
)
    1
end
function page_count(
    d::PdfDocument,
    page::Integer,
)
    1
end
"""
            },
        )
        self.assertEqual(
            got,
            {"AbstractString.open_document/1", "PdfDocument.page_count/2", "PdfDocument"},
        )

    def test_r_counts_required_arguments(self):
        got = names(
            gate.r_methods,
            {
                "r/NAMESPACE": "export(pdf_open, pdf_text)\n",
                "r/R/a.R": "pdf_open <- function(path, password = NULL) {\n}\n"
                "pdf_text <- function(doc, page) {\n}\n",
            },
        )
        self.assertEqual(got, {"pdfoxide::pdf_open/1", "pdfoxide::pdf_text/2"})


class Base(unittest.TestCase):
    MANIFEST = {
        "name_format": getattr(gate, "NAME_FORMAT", 2),
        "tiers": {"go": {"tier": "full"}},
        "exports": ["f"],
        "surfaces": {"go:methods": {"names": ["Doc.Close"]}},
    }

    def test_a_name_the_base_sources_expose_cannot_be_dropped_by_updating(self):
        # The manifest was rewritten without `Doc.Open` (as --update does):
        # only the base's sources still show it was exposed.
        failures, _ = gate.check(
            self.MANIFEST,
            ["f"],
            {"go:methods": ["Doc.Close"]},
            base=None,
            base_surfaces={"go:methods": ["Doc.Close", "Doc.Open"]},
        )
        self.assertTrue(any("Doc.Open" in f for f in failures), failures)

    def test_a_removed_entry_with_a_reason_allows_it(self):
        manifest = {
            **self.MANIFEST,
            "surfaces": {
                "go:methods": {"names": ["Doc.Close"], "removed": {"Doc.Open": "renamed"}}
            },
        }
        failures, _ = gate.check(
            manifest,
            ["f"],
            {"go:methods": ["Doc.Close"]},
            base_surfaces={"go:methods": ["Doc.Close", "Doc.Open"]},
        )
        self.assertEqual(failures, [])

    def test_a_manifest_in_an_older_name_format_fails(self):
        failures, _ = gate.check(
            {**self.MANIFEST, "name_format": 1}, ["f"], {"go:methods": ["Doc.Close"]}
        )
        self.assertTrue(any("format" in f for f in failures), failures)


if __name__ == "__main__":
    unittest.main()
