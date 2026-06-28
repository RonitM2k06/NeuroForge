package com.neuroforge.core.device.cpu;

import com.neuroforge.core.api.Device;
import com.neuroforge.core.api.MemoryManager;
import com.neuroforge.core.storage.panama.PanamaMemoryManager;

/**
 * Represents the host CPU device.
 */
public final class CpuDevice implements Device {
    private static final CpuDevice INSTANCE = new CpuDevice();
    
    private final MemoryManager memoryManager;

    private CpuDevice() {
        this.memoryManager = new PanamaMemoryManager(this);
    }

    public static CpuDevice getInstance() {
        return INSTANCE;
    }

    @Override
    public String name() {
        return "CPU";
    }

    @Override
    public int id() {
        return 0; // Host CPU is typically device 0
    }

    @Override
    public MemoryManager memoryManager() {
        return memoryManager;
    }

    @Override
    public void synchronize() {
        // CPU operations are typically synchronous unless dispatched to an ExecutionEngine thread pool.
        // For the raw device abstraction, synchronize is a no-op on CPU.
    }
}
