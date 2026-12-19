//go:build !cgo

package pdfoxide

import "testing"

func TestPurego_ReadsAnswerInTheirShape(t *testing.T) {
	requireLib(t)
	checkReads(t)
}

func TestPurego_ConversionsTakeOptions(t *testing.T) {
	requireLib(t)
	checkConversionOptions(t)
}

func TestPurego_TextComesInContentStreamOrderWithMetrics(t *testing.T) {
	requireLib(t)
	checkTextOrderAndMetrics(t)
}
