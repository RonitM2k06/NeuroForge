package com.neuroforge.core.backend.cuda;

import com.neuroforge.core.DType;
import com.neuroforge.core.Shape;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.impl.DefaultTensorFactory;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;

class CudaTest {

    @Test
    void testDeviceTransfers() {
        // Create tensor on CPU
        Tensor cpuTensor = DefaultTensorFactory.getInstance().builder(
            Shape.of(128, 128), DType.FLOAT32, 
            new com.neuroforge.core.api.Device() {
                @Override public String name() { return "CPU"; }
                @Override public int id() { return 0; }
                @Override public com.neuroforge.core.api.MemoryManager memoryManager() { return new com.neuroforge.core.storage.panama.PanamaMemoryManager(this); }
                @Override public void synchronize() {}
            }
        ).build();
        
        assertEquals("CPU", cpuTensor.device().name());
        
        // Transfer to CUDA
        Tensor cudaTensor = cpuTensor.toCuda();
        assertEquals("CUDA:0", cudaTensor.device().name());
        
        // Cuda operations (mocked kernel launch returning empty tensor)
        Tensor result = cudaTensor.matmul(cudaTensor);
        assertEquals("CUDA:0", result.device().name());
    }
}
