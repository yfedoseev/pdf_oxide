/*
 * Copyright 2025-2027 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */
package fyi.oxide.pdf.text;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import fyi.oxide.pdf.geometry.BBox;
import org.junit.jupiter.api.Test;

class TextCharTest {
    private static final BBox BOX = new BBox(0, 0, 5, 10);

    @Test
    void aCharacterBuiltWithoutTheFlagIsNotSynthetic() {
        assertFalse(new TextChar('a', BOX, 1.0f).synthetic());
    }

    @Test
    void theFlagIsReadBackAndTakesPartInEqualityAndTheString() {
        TextChar inserted = new TextChar(' ', BOX, 1.0f, true);
        assertTrue(inserted.synthetic());
        assertNotEquals(inserted, new TextChar(' ', BOX, 1.0f, false));
        assertEquals(inserted, new TextChar(' ', BOX, 1.0f, true));
        assertTrue(inserted.toString().contains("synthetic=true"));
    }
}
