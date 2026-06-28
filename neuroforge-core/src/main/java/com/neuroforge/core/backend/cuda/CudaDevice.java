package com.neuroforge.core.backend.cuda;
import com.neuroforge.core.api.Device;
import com.neuroforge.core.api.MemoryManager;

public class CudaDevice implements Device {
    private static final CudaDevice INSTANCE = new CudaDevice();
    private final CudaMemoryManager memoryManager = new CudaMemoryManager();
    
    public static CudaDevice getInstance() { return INSTANCE; }
    
    @Override public String name() { return "CUDA:0"; }
    @Override public int id() { return 1; }
    @Override public MemoryManager memoryManager() { return memoryManager; }
    @Override public void synchronize() { CudaStream.getDefault().synchronize(); }
}
