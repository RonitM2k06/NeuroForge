package com.neuroforge.core.storage;

import com.neuroforge.core.api.Allocation;
import com.neuroforge.core.api.MemoryManager;
import com.neuroforge.core.api.TensorStorage;
import com.neuroforge.core.storage.impl.DefaultAllocation;
import com.neuroforge.core.storage.impl.RefCountingTensorStorage;
import com.neuroforge.core.storage.panama.PanamaMemoryHandle;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class TensorStorageTest {

    static class MockMemoryManager implements MemoryManager {
        boolean wasFreed = false;
        @Override public com.neuroforge.core.api.Device device() { return null; }
        @Override public Allocation allocate(long bytes) { return null; }
        @Override public void free(Allocation allocation) { wasFreed = true; }
        @Override public com.neuroforge.core.api.MemoryHandle allocate(long elements, com.neuroforge.core.DType dtype) { return null; }
        @Override public void free(com.neuroforge.core.api.MemoryHandle handle) {}
    }

    @Test
    void testReferenceCountingLifecycle() {
        PanamaMemoryHandle handle = new PanamaMemoryHandle(100);
        Allocation alloc = new DefaultAllocation(handle, 0, 100);
        MockMemoryManager manager = new MockMemoryManager();
        
        TensorStorage storage = new RefCountingTensorStorage(alloc, manager);
        assertFalse(storage.isReleased());
        
        storage.acquire(); // ref count = 2
        assertFalse(storage.isReleased());
        
        storage.release(); // ref count = 1
        assertFalse(manager.wasFreed);
        
        storage.release(); // ref count = 0
        assertTrue(storage.isReleased());
        assertTrue(manager.wasFreed);
    }

    @Test
    void testExceptionOnAcquireAfterRelease() {
        PanamaMemoryHandle handle = new PanamaMemoryHandle(100);
        Allocation alloc = new DefaultAllocation(handle, 0, 100);
        MockMemoryManager manager = new MockMemoryManager();
        
        TensorStorage storage = new RefCountingTensorStorage(alloc, manager);
        storage.release(); // Free immediately
        
        assertThrows(IllegalStateException.class, storage::acquire);
        assertThrows(IllegalStateException.class, storage::allocation);
    }
}
