//go:build !cgo

package pdfoxide

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// The purego loader looks for the native library where every binding looks:
// PDF_OXIDE_LIB_PATH (the file), then PDF_OXIDE_LIB_DIR (a directory holding
// it), then the installer's cache and the system. Only the lookup runs here.

func touchLib(t *testing.T, dir, name string) string {
	t.Helper()
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestLookupLoadsTheFileTheLibraryPathNames(t *testing.T) {
	dir := t.TempDir()
	lib := touchLib(t, dir, "custom-name.so")
	t.Setenv("PDF_OXIDE_LIB_DIR", "")
	t.Setenv("PDF_OXIDE_LIB_PATH", lib)
	got, err := locateLib()
	if err != nil || got != lib {
		t.Fatalf("locateLib() = %q, %v; want %q", got, err, lib)
	}
}

func TestLookupFailsNamingALibraryPathThatDoesNotExist(t *testing.T) {
	t.Setenv("PDF_OXIDE_LIB_DIR", "")
	t.Setenv("PDF_OXIDE_LIB_PATH", filepath.Join(t.TempDir(), "absent.so"))
	_, err := locateLib()
	if err == nil || !strings.Contains(err.Error(), "PDF_OXIDE_LIB_PATH") {
		t.Fatalf("locateLib() error = %v; want one naming PDF_OXIDE_LIB_PATH", err)
	}
}

func TestLookupLooksInTheLibraryDir(t *testing.T) {
	dir := t.TempDir()
	lib := touchLib(t, dir, libBasename())
	t.Setenv("PDF_OXIDE_LIB_PATH", "")
	t.Setenv("PDF_OXIDE_LIB_DIR", dir)
	got, err := locateLib()
	if err != nil || got != lib {
		t.Fatalf("locateLib() = %q, %v; want %q", got, err, lib)
	}
}

func TestLookupPrefersTheLibraryPathToTheLibraryDir(t *testing.T) {
	dir := t.TempDir()
	touchLib(t, dir, libBasename())
	lib := touchLib(t, dir, "chosen.so")
	t.Setenv("PDF_OXIDE_LIB_DIR", dir)
	t.Setenv("PDF_OXIDE_LIB_PATH", lib)
	got, err := locateLib()
	if err != nil || got != lib {
		t.Fatalf("locateLib() = %q, %v; want %q", got, err, lib)
	}
}

func TestLookupRefusesALibraryOfAnotherVersion(t *testing.T) {
	err := versionMismatch("0.3.70", "/opt/dev/libpdf_oxide.so")
	if err == nil || !strings.Contains(err.Error(), "0.3.70") ||
		!strings.Contains(err.Error(), bindingVersion) ||
		!strings.Contains(err.Error(), "/opt/dev/libpdf_oxide.so") {
		t.Fatalf("versionMismatch = %v; want an error naming both versions and the path", err)
	}
	if err := versionMismatch(bindingVersion, "/x.so"); err != nil {
		t.Fatalf("a matching version is refused: %v", err)
	}
}

func TestLookupFailsWhenTheLibraryPathIsADirectory(t *testing.T) {
	t.Setenv("PDF_OXIDE_LIB_DIR", "")
	t.Setenv("PDF_OXIDE_LIB_PATH", t.TempDir())
	_, err := locateLib()
	if err == nil || !strings.Contains(err.Error(), "is a directory") {
		t.Fatalf("locateLib() error = %v; want one saying PDF_OXIDE_LIB_PATH is a directory", err)
	}
}

func TestLookupFallsThroughALibraryDirWithoutTheLibrary(t *testing.T) {
	t.Setenv("PDF_OXIDE_LIB_PATH", "")
	t.Setenv("PDF_OXIDE_LIB_DIR", t.TempDir())
	got, err := locateLib()
	if err != nil || strings.HasPrefix(got, os.Getenv("PDF_OXIDE_LIB_DIR")) {
		t.Fatalf("locateLib() = %q, %v; want the next place searched", got, err)
	}
}
