package fyi.oxide.pdf.internal;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;

/**
 * The native library is loaded once: a caller that arrives while another
 * caller's load runs waits for it instead of returning before the library
 * is there, and a load that fails is run again by the next caller.
 */
class ALoadRunsOnceAndOthersWaitForItTest {

    @Test
    void aCallerArrivingDuringTheLoadWaitsForIt() throws Exception {
        CountDownLatch inside = new CountDownLatch(1);
        CountDownLatch release = new CountDownLatch(1);
        AtomicInteger loads = new AtomicInteger();
        LoadOnce once = new LoadOnce(() -> {
            loads.incrementAndGet();
            inside.countDown();
            await(release);
        });
        ExecutorService pool = Executors.newFixedThreadPool(2);
        try {
            Future<?> first = pool.submit(once::ensure);
            assertThat(inside.await(10, TimeUnit.SECONDS)).isTrue();
            Future<?> second = pool.submit(once::ensure);
            // The second caller must still be waiting while the load runs.
            Thread.sleep(200);
            assertThat(second.isDone()).isFalse();
            release.countDown();
            first.get(10, TimeUnit.SECONDS);
            second.get(10, TimeUnit.SECONDS);
            assertThat(loads.get()).isEqualTo(1);
            once.ensure();
            assertThat(loads.get()).isEqualTo(1);
        } finally {
            pool.shutdownNow();
        }
    }

    @Test
    void aFailedLoadIsRunAgainByTheNextCaller() {
        AtomicInteger loads = new AtomicInteger();
        LoadOnce once = new LoadOnce(() -> {
            if (loads.incrementAndGet() == 1) {
                throw new UnsatisfiedLinkError("the first load fails");
            }
        });
        assertThatThrownBy(once::ensure)
                .isInstanceOf(UnsatisfiedLinkError.class)
                .hasMessage("the first load fails");
        once.ensure();
        assertThat(loads.get()).isEqualTo(2);
    }

    private static void await(CountDownLatch latch) {
        try {
            latch.await(10, TimeUnit.SECONDS);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }
}
