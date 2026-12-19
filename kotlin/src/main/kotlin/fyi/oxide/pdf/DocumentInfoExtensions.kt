// Null-safe views of the document information dictionary's `Optional`
// fields, for Kotlin callers; see PdfOxide.kt for the rest of the facade.
package fyi.oxide.pdf

import fyi.oxide.pdf.metadata.DocumentInfo

// ── DocumentInfo (Optional -> nullable) ────────────────────────────────────

/** Information dictionary `/Title`, or `null`. */
fun DocumentInfo.titleOrNull(): String? = title().orElse(null)

/** Information dictionary `/Author`, or `null`. */
fun DocumentInfo.authorOrNull(): String? = author().orElse(null)

/** Information dictionary `/Subject`, or `null`. */
fun DocumentInfo.subjectOrNull(): String? = subject().orElse(null)

/** Information dictionary `/Keywords`, or `null`. */
fun DocumentInfo.keywordsOrNull(): String? = keywords().orElse(null)

/** Information dictionary `/Creator`, or `null`. */
fun DocumentInfo.creatorOrNull(): String? = creator().orElse(null)

/** Information dictionary `/Producer`, or `null`. */
fun DocumentInfo.producerOrNull(): String? = producer().orElse(null)

/** Information dictionary `/CreationDate` (raw PDF date string), or `null`. */
fun DocumentInfo.creationDateOrNull(): String? = creationDate().orElse(null)

/** Information dictionary `/ModDate` (raw PDF date string), or `null`. */
fun DocumentInfo.modificationDateOrNull(): String? = modificationDate().orElse(null)
