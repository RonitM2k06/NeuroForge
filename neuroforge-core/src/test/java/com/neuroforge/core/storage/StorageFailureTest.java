package com.neuroforge.core.storage;

import com.neuroforge.core.api.Allocation;
import com.neuroforge.core.device.cpu.CpuDevice;
import com.neuroforge.core.storage.impl.RefCountingTensorStorage;
import com.neuroforge.core.storage.panama.PanamaMemoryManager;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class StorageFailureTest {

    @Test
    void testDoubleReleaseThrowsException() {
        PanamaMemoryManager manager = new PanamaMemoryManager(CpuDevice.getInstance());
        Allocation allocation = manager.allocate(1024);
        RefCountingTensorStorage storage = new RefCountingTensorStorage(allocation, manager);

        storage.release(); // Count drops to 0, memory freed
        assertTrue(storage.isReleased());

        assertThrows(IllegalStateException.class, storage::release, "Double release should throw IllegalStateException");
    }

    @Test
    void testAcquireAfterReleaseThrowsException() {
        PanamaMemoryManager manager = new PanamaMemoryManager(CpuDevice.getInstance());
        Allocation allocation = manager.allocate(1024);
        RefCountingTensorStorage storage = new RefCountingTensorStorage(allocation, manager);

        storage.release();
        assertThrows(IllegalStateException.class, storage::acquire, "Acquire after release should throw IllegalStateException");
    }
    
    @Test
    void testAccessAllocationAfterReleaseThrowsException() {
        PanamaMemoryManager manager = new PanamaMemoryManager(CpuDevice.getInstance());
        Allocation allocation = manager.allocate(1024);
        RefCountingTensorStorage storage = new RefCountingTensorStorage(allocation, manager);

        storage.release();
        assertThrows(IllegalStateException.class, storage::allocation, "Accessing allocation after release should throw IllegalStateException");
    }
}
