package com.neuroforge.core.storage.pool;

import com.neuroforge.core.DType;
import com.neuroforge.core.Shape;
import com.neuroforge.core.api.Device;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.impl.DefaultTensorFactory;
import org.junit.jupiter.api.Test;

import java.lang.foreign.MemorySegment;

import static org.junit.jupiter.api.Assertions.assertEquals;

class MemoryPoolTest {
    static final Device CPU_DEVICE = new Device() {
        @Override public String name() { return "CPU"; }
        @Override public int id() { return 0; }
        @Override public com.neuroforge.core.api.MemoryManager memoryManager() {
            return new com.neuroforge.core.storage.panama.PanamaMemoryManager(this);
        }
        @Override public void synchronize() {}
    };

    @Test
    void testSlabAllocator() {
        SlabAllocator allocator = TensorRecycler.getAllocator();
        
        long size = 1024 * 1024; // 1MB
        MemorySegment seg1 = allocator.allocate(size);
        assertEquals(size, seg1.byteSize());
        
        allocator.free(seg1);
        
        MemorySegment seg2 = allocator.allocate(size);
        assertEquals(size, seg2.byteSize());
        
        assertEquals(1, allocator.stats().reuses);
    }
}
