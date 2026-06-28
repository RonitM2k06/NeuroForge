package com.neuroforge.core.storage.panama;

import com.neuroforge.core.api.Allocation;
import com.neuroforge.core.api.Device;
import com.neuroforge.core.api.MemoryManager;
import com.neuroforge.core.storage.impl.DefaultAllocation;

import java.util.Objects;

/**
 * A {@link MemoryManager} that allocates physical memory on the host CPU
 * utilizing Project Panama's off-heap capabilities.
 */
public final class PanamaMemoryManager implements MemoryManager {
    private final Device device;

    /**
     * Constructs a new PanamaMemoryManager.
     *
     * @param device the CPU device owning this manager.
     */
    public PanamaMemoryManager(Device device) {
        this.device = Objects.requireNonNull(device, "Device cannot be null");
    }

    @Override
    public Device device() {
        return device;
    }

    @Override
    public Allocation allocate(long bytes) {
        if (bytes < 0) {
            throw new IllegalArgumentException("Allocation size must be non-negative.");
        }
        // For now, every allocation creates a new MemoryHandle (no pooling).
        // Future iterations will implement slab allocation here.
        PanamaMemoryHandle handle = new PanamaMemoryHandle(bytes);
        return new DefaultAllocation(handle, 0, bytes);
    }

    @Override
    public void free(Allocation allocation) {
        Objects.requireNonNull(allocation, "Allocation cannot be null");
        if (allocation.handle() != null) {
            allocation.handle().close();
        }
    }

    @Override public com.neuroforge.core.api.MemoryHandle allocate(long elements, com.neuroforge.core.DType dtype) {
        return new PanamaMemoryHandle(elements * dtype.bytes());
    }
    
    @Override public void free(com.neuroforge.core.api.MemoryHandle handle) { 
        if (handle != null) handle.close(); 
    }
}
