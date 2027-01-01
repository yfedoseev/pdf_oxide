//go:build cgo

package pdfoxide

import "testing"

func TestReadsAnswerInTheirShape(t *testing.T)                  { checkReads(t) }
func TestConversionsTakeOptions(t *testing.T)                   { checkConversionOptions(t) }
func TestTextComesInContentStreamOrderWithMetrics(t *testing.T) { checkTextOrderAndMetrics(t) }
func TestCharsAreReadWithoutToUnicodeWhenAsked(t *testing.T)    { checkCharsWithoutToUnicode(t) }
