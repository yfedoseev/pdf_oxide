// SPDX-License-Identifier: MIT OR Apache-2.0

package pdfoxide

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
)

// The C interface reads a string up to its first NUL. One with a NUL inside is
// refused before the call: a path would name another file than the one the
// caller checked, and a password would be cut short.

func TestAPathWithANulIsRefusedAndWritesNothing(t *testing.T) {
	path := filepath.Join(t.TempDir(), "report.pdf")
	pdf, err := FromText("text")
	if err != nil {
		t.Fatal(err)
	}
	defer pdf.Close()
	if err := pdf.Save(path + "\x00.txt"); !errors.Is(err, ErrInvalidArgument) {
		t.Errorf("Save: %v", err)
	}
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Errorf("a file was written at the path before the NUL")
	}
	if _, err := Open(path + "\x00.txt"); !errors.Is(err, ErrInvalidArgument) {
		t.Errorf("Open: %v", err)
	}
	if _, err := OpenEditor(path + "\x00.txt"); !errors.Is(err, ErrInvalidArgument) {
		t.Errorf("OpenEditor: %v", err)
	}
}

func TestAPasswordOrTextWithANulIsRefused(t *testing.T) {
	if _, err := OpenWithPassword("file.pdf", "sec\x00ret"); !errors.Is(err, ErrInvalidArgument) {
		t.Errorf("OpenWithPassword: %v", err)
	}
	if _, err := FromText("cut\x00here"); !errors.Is(err, ErrInvalidArgument) {
		t.Errorf("FromText: %v", err)
	}
}
