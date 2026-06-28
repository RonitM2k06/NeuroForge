package com.neuroforge.core.backend.vector;

import com.neuroforge.core.DType;
import com.neuroforge.core.Shape;
import com.neuroforge.core.api.Device;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.impl.DefaultTensorFactory;
import org.junit.jupiter.api.Test;

import java.lang.foreign.ValueLayout;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class VectorKernelTest {
    static final Device CPU_DEVICE = new Device() {
        @Override public String name() { return "CPU"; }
        @Override public int id() { return 0; }
        @Override public com.neuroforge.core.api.MemoryManager memoryManager() {
            return new com.neuroforge.core.storage.panama.PanamaMemoryManager(this);
        }
        @Override public void synchronize() {}
    };

    @Test
    void testVectorGemm() {
        Tensor a = DefaultTensorFactory.getInstance().builder(Shape.of(128, 128), DType.FLOAT32, CPU_DEVICE).build();
        Tensor b = DefaultTensorFactory.getInstance().builder(Shape.of(128, 128), DType.FLOAT32, CPU_DEVICE).build();
        
        var aSeg = a.storage().handle().segment();
        var bSeg = b.storage().handle().segment();
        
        for(long i=0; i<128*128; i++) {
            aSeg.setAtIndex(ValueLayout.JAVA_FLOAT, i, 1.0f);
            bSeg.setAtIndex(ValueLayout.JAVA_FLOAT, i, 2.0f);
        }
        
        Tensor c = a.matmul(b);
        
        var cSeg = c.storage().handle().segment();
        // Each element of c should be 128 * (1.0 * 2.0) = 256.0
        assertEquals(256.0f, cSeg.getAtIndex(ValueLayout.JAVA_FLOAT, 0));
        assertEquals(256.0f, cSeg.getAtIndex(ValueLayout.JAVA_FLOAT, 128*128 - 1));
    }
    
    @Test
    void testVectorAdd() {
        Tensor a = DefaultTensorFactory.getInstance().builder(Shape.of(1024), DType.FLOAT32, CPU_DEVICE).build();
        Tensor b = DefaultTensorFactory.getInstance().builder(Shape.of(1024), DType.FLOAT32, CPU_DEVICE).build();
        
        var aSeg = a.storage().handle().segment();
        var bSeg = b.storage().handle().segment();
        for(long i=0; i<1024; i++) {
            aSeg.setAtIndex(ValueLayout.JAVA_FLOAT, i, (float)i);
            bSeg.setAtIndex(ValueLayout.JAVA_FLOAT, i, 10.0f);
        }
        
        Tensor c = a.add(b);
        var cSeg = c.storage().handle().segment();
        assertEquals(10.0f, cSeg.getAtIndex(ValueLayout.JAVA_FLOAT, 0));
        assertEquals(1033.0f, cSeg.getAtIndex(ValueLayout.JAVA_FLOAT, 1023));
    }
}
