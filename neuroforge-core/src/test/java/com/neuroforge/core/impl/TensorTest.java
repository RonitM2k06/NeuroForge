package com.neuroforge.core.impl;

import com.neuroforge.core.DType;
import com.neuroforge.core.Shape;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.device.cpu.CpuDevice;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class TensorTest {

    @Test
    void testTensorLifecycle() {
        DefaultTensorFactory factory = DefaultTensorFactory.getInstance();
        CpuDevice device = CpuDevice.getInstance();
        
        Tensor tensor = factory.zeros(Shape.of(10, 10), DType.FLOAT32, device);
        
        assertNotNull(tensor.shape());
        assertEquals(100, tensor.shape().size());
        assertEquals(DType.FLOAT32, tensor.dtype());
        assertFalse(tensor.storage().isReleased());
        
        tensor.close();
        
        // After close, storage should be released
        assertTrue(tensor.storage().isReleased());
        
        // After close, accessing metadata should throw an exception
        assertThrows(IllegalStateException.class, tensor::shape);
    }

    @Test
    void testTensorBuilder() {
        DefaultTensorFactory factory = DefaultTensorFactory.getInstance();
        CpuDevice device = CpuDevice.getInstance();
        
        try (Tensor tensor = factory.builder(Shape.of(5), DType.INT32, device)
                .requiresGrad(true)
                .build()) {
            
            assertTrue(tensor.flags().requiresGrad());
            assertEquals(DType.INT32, tensor.dtype());
            assertFalse(tensor.storage().isReleased());
        }
        // Try-with-resources auto closes the tensor.
    }
    
    @Test
    void testUnsupportedOperations() {
        DefaultTensorFactory factory = DefaultTensorFactory.getInstance();
        CpuDevice device = CpuDevice.getInstance();
        
        try (Tensor tensor = factory.zeros(Shape.scalar(), DType.FLOAT32, device)) {
            Tensor result = tensor.add(tensor);
            assertNotNull(result);
            assertThrows(IllegalStateException.class, tensor::backward);
            Tensor reshaped = tensor.reshape(1);
            assertNotNull(reshaped);
        }
    }
}
