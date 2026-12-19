/* Re-export the pdf_oxide C ABI header for the Swift system-library module.
 * The header's directory reaches the compiler from pkg-config (the Cflags of
 * pdf_oxide.pc, written by swift/scripts/write-pkg-config.sh). */
#include <pdf_oxide_c/pdf_oxide.h>
