/*
 * Copyright 2025-2027 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */
package fyi.oxide.pdf.internal;

import java.util.Objects;

/**
 * Runs a load once, and only counts it done once it succeeded.
 *
 * <p>A caller that arrives while another caller's load runs waits for it,
 * instead of returning before the library is there. A load that fails is
 * not counted, so the next caller (one that was waiting among them) runs it
 * again and sees its real error.
 */
final class LoadOnce {
    private final Runnable load;
    private volatile boolean done;

    LoadOnce(Runnable load) {
        this.load = Objects.requireNonNull(load, "load");
    }

    void ensure() {
        if (done) {
            return;
        }
        synchronized (this) {
            if (done) {
                return;
            }
            load.run();
            done = true;
        }
    }
}
