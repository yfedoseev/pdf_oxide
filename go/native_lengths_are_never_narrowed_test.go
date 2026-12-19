package pdfoxide

import (
	"errors"
	"math"
	"testing"
)

// A native buffer length the platform's int cannot hold is refused, and an
// input longer than the C interface's 32-bit length is refused: neither is
// narrowed to a shorter length.
func TestNativeLengthsAreNeverNarrowed(t *testing.T) {
	if n, err := nativeLen(1 << 20); err != nil || n != 1<<20 {
		t.Fatalf("a length the platform holds: %d, %v", n, err)
	}
	if math.MaxInt < math.MaxUint64 {
		if _, err := nativeLen(uint64(math.MaxInt) + 1); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("a length past the platform's int was not refused: %v", err)
		}
	}
	if err := checkInputLen(math.MaxInt32); err != nil {
		t.Fatalf("the largest input the interface takes was refused: %v", err)
	}
	if math.MaxInt > math.MaxInt32 {
		past := int(int64(math.MaxInt32) + 1)
		if err := checkInputLen(past); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("an input past the 32-bit length was not refused: %v", err)
		}
	}
}
