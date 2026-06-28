package com.neuroforge.core.semantics;

import com.neuroforge.core.DType;
import com.neuroforge.core.Shape;
import com.neuroforge.core.api.Device;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.impl.DefaultTensorFactory;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class TensorSemanticsTest {
    static final Device CPU_DEVICE = new Device() {
        @Override public String name() { return "CPU"; }
        @Override public int id() { return 0; }
        @Override public com.neuroforge.core.api.MemoryManager memoryManager() {
            return new com.neuroforge.core.storage.panama.PanamaMemoryManager(this);
        }
        @Override public void synchronize() {}
    };

    @Test
    void testTransposeZeroCopy() {
        Tensor t = DefaultTensorFactory.getInstance().builder(Shape.of(10, 20), DType.FLOAT32, CPU_DEVICE).build();
        assertTrue(t.isContiguous());
        
        Tensor transposed = t.transpose(0, 1);
        
        assertArrayEquals(new long[]{20, 10}, transposed.shape().dimensions());
        assertFalse(transposed.isContiguous());
        assertTrue(t.aliases(transposed)); // Zero copy check
    }

    @Test
    void testReshapeContiguous() {
        Tensor t = DefaultTensorFactory.getInstance().builder(Shape.of(2, 5), DType.FLOAT32, CPU_DEVICE).build();
        Tensor reshaped = t.reshape(10);
        
        assertTrue(reshaped.isContiguous());
        assertTrue(t.aliases(reshaped));
    }

    @Test
    void testSliceZeroCopy() {
        Tensor t = DefaultTensorFactory.getInstance().builder(Shape.of(100), DType.FLOAT32, CPU_DEVICE).build();
        Tensor sliced = t.slice(0, 10, 50, 2);
        
        assertEquals(20, sliced.shape().dim(0));
        assertFalse(sliced.isContiguous()); // step > 1
        assertTrue(t.aliases(sliced));
    }

    @Test
    void testContiguousFallback() {
        Tensor t = DefaultTensorFactory.getInstance().builder(Shape.of(10, 10), DType.FLOAT32, CPU_DEVICE).build();
        Tensor sliced = t.slice(0, 0, 5, 2); // Non-contiguous
        
        Tensor contiguous = sliced.contiguous();
        assertTrue(contiguous.isContiguous());
        assertFalse(t.aliases(contiguous)); // Proves data was physically copied to new storage
    }
}
