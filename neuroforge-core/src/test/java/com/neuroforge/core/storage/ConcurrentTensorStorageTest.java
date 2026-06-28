package com.neuroforge.core.storage;

import com.neuroforge.core.api.Allocation;
import com.neuroforge.core.device.cpu.CpuDevice;
import com.neuroforge.core.storage.impl.RefCountingTensorStorage;
import com.neuroforge.core.storage.panama.PanamaMemoryManager;
import org.junit.jupiter.api.Test;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

import static org.junit.jupiter.api.Assertions.*;

class ConcurrentTensorStorageTest {

    @Test
    void testConcurrentAcquireAndRelease() throws InterruptedException {
        PanamaMemoryManager manager = new PanamaMemoryManager(CpuDevice.getInstance());
        Allocation allocation = manager.allocate(1024);
        RefCountingTensorStorage storage = new RefCountingTensorStorage(allocation, manager);

        int threads = 100;
        int operationsPerThread = 1000;
        ExecutorService executor = Executors.newFixedThreadPool(10);
        CountDownLatch startLatch = new CountDownLatch(1);
        CountDownLatch doneLatch = new CountDownLatch(threads);

        for (int i = 0; i < threads; i++) {
            executor.submit(() -> {
                try {
                    startLatch.await();
                    for (int j = 0; j < operationsPerThread; j++) {
                        storage.acquire();
                        Thread.yield(); // Force context switching
                        storage.release();
                    }
                } catch (Exception e) {
                    fail("Exception in thread: " + e.getMessage());
                } finally {
                    doneLatch.countDown();
                }
            });
        }

        startLatch.countDown(); // unleash all threads simultaneously
        doneLatch.await(); // wait for completion
        executor.shutdown();

        // The base reference count is 1. All threads acquired and released equally.
        // Therefore, the storage should not be released yet.
        assertFalse(storage.isReleased());
        
        // Performing the final release
        storage.release();
        assertTrue(storage.isReleased());
    }
}
