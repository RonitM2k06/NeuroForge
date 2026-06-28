package com.neuroforge.core.storage.panama;

import com.neuroforge.core.api.Allocation;
import com.neuroforge.core.device.cpu.CpuDevice;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class PanamaMemoryManagerTest {

    @Test
    void testAllocationAndFree() {
        CpuDevice device = CpuDevice.getInstance();
        PanamaMemoryManager manager = new PanamaMemoryManager(device);
        
        Allocation alloc = manager.allocate(1024);
        assertNotNull(alloc);
        assertNotNull(alloc.handle());
        assertEquals(1024, alloc.size());
        assertEquals(0, alloc.offset());
        
        // Ensure memory is accessible and not closed
        PanamaMemoryHandle handle = (PanamaMemoryHandle) alloc.handle();
        assertTrue(handle.address() != 0);
        
        manager.free(alloc);
        
        // After freeing, accessing the address should throw an exception
        assertThrows(IllegalStateException.class, handle::address);
    }

    @Test
    void testNegativeAllocation() {
        CpuDevice device = CpuDevice.getInstance();
        PanamaMemoryManager manager = new PanamaMemoryManager(device);
        
        assertThrows(IllegalArgumentException.class, () -> manager.allocate(-1));
    }
}
