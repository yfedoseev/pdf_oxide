//go:build cgo

package pdfoxide

import (
	"os"
	"strconv"
	"strings"
	"testing"
)

// A table's cells are read before ExtractTables returns and the native list is
// freed, so the cells are still there afterwards and repeated extraction is safe.
func TestTableCellsReadAfterTheNativeListIsFreed(t *testing.T) {
	doc, err := Open("../tests/fixtures/multi_column_table.pdf")
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer doc.Close()
	var first []Table
	for i := 0; i < 50; i++ {
		tables, err := doc.ExtractTables(0)
		if err != nil {
			t.Fatalf("ExtractTables: %v", err)
		}
		if i == 0 {
			first = tables
		}
	}
	if len(first) != 1 {
		t.Fatalf("expected the fixture's one table, got %d", len(first))
	}
	table := first[0]
	if table.RowCount != 5 || table.ColCount != 4 {
		t.Fatalf("table shape %dx%d, want 5x4", table.RowCount, table.ColCount)
	}
	// Read after fifty later extractions have come and gone.
	if got := table.CellText(0, 0); got != "Year" {
		t.Errorf("first cell %q, want Year", got)
	}
	filled := 0
	for r := 0; r < table.RowCount; r++ {
		for c := 0; c < table.ColCount; c++ {
			if table.CellText(r, c) != "" {
				filled++
			}
		}
	}
	if filled < 10 {
		t.Errorf("only %d of 20 cells hold text", filled)
	}
	if got := table.CellText(-1, 0) + table.CellText(0, 99) + table.CellText(99, 0); got != "" {
		t.Errorf("cells outside the table read %q", got)
	}
}

func residentKB(t *testing.T) int {
	t.Helper()
	status, err := os.ReadFile("/proc/self/status")
	if err != nil {
		t.Skip("no /proc: native memory cannot be measured here")
	}
	for _, line := range strings.Split(string(status), "\n") {
		if strings.HasPrefix(line, "VmRSS:") {
			fields := strings.Fields(line)
			kb, _ := strconv.Atoi(fields[1])
			return kb
		}
	}
	t.Skip("no VmRSS in /proc/self/status")
	return 0
}

// Every ExtractTables call frees the native table list it was given. Kept, the
// 3000 calls below leave about 29 MB behind; freed, they leave about 3 MB.
func TestExtractTablesFreesTheNativeListItIsGiven(t *testing.T) {
	doc, err := Open("../tests/fixtures/multi_column_table.pdf")
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer doc.Close()
	for i := 0; i < 200; i++ {
		if _, err := doc.ExtractTables(0); err != nil {
			t.Fatalf("ExtractTables: %v", err)
		}
	}
	before := residentKB(t)
	for i := 0; i < 3000; i++ {
		if _, err := doc.ExtractTables(0); err != nil {
			t.Fatalf("ExtractTables: %v", err)
		}
	}
	if grown := residentKB(t) - before; grown > 15_000 {
		t.Fatalf("native memory grew %d KB over 3000 ExtractTables calls: the table list is not freed", grown)
	}
}
