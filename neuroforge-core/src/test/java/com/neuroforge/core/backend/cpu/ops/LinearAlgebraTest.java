package com.neuroforge.core.backend.cpu.ops;

import com.neuroforge.core.DType;
import com.neuroforge.core.Shape;
import com.neuroforge.core.api.Device;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.impl.DefaultTensorFactory;
import org.junit.jupiter.api.Test;

import java.lang.foreign.ValueLayout;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;

class LinearAlgebraTest {
    static final Device CPU_DEVICE = new Device() {
        @Override public String name() { return "CPU"; }
        @Override public int id() { return 0; }
        @Override public com.neuroforge.core.api.MemoryManager memoryManager() {
            return new com.neuroforge.core.storage.panama.PanamaMemoryManager(this);
        }
        @Override public void synchronize() {}
    };

    @Test
    void testDotProduct() {
        Tensor a = DefaultTensorFactory.getInstance().builder(Shape.of(3), DType.FLOAT32, CPU_DEVICE).build();
        Tensor b = DefaultTensorFactory.getInstance().builder(Shape.of(3), DType.FLOAT32, CPU_DEVICE).build();
        
        var segA = a.storage().handle().segment();
        var segB = b.storage().handle().segment();
        segA.setAtIndex(ValueLayout.JAVA_FLOAT, 0, 1f); segA.setAtIndex(ValueLayout.JAVA_FLOAT, 1, 2f); segA.setAtIndex(ValueLayout.JAVA_FLOAT, 2, 3f);
        segB.setAtIndex(ValueLayout.JAVA_FLOAT, 0, 4f); segB.setAtIndex(ValueLayout.JAVA_FLOAT, 1, 5f); segB.setAtIndex(ValueLayout.JAVA_FLOAT, 2, 6f);
        
        Tensor result = a.dot(b);
        float dot = result.storage().handle().segment().getAtIndex(ValueLayout.JAVA_FLOAT, 0);
        assertEquals(32f, dot); // 1*4 + 2*5 + 3*6 = 4 + 10 + 18 = 32
    }

    @Test
    void testGemm() {
        // A: 2x2, B: 2x2
        Tensor a = DefaultTensorFactory.getInstance().builder(Shape.of(2, 2), DType.FLOAT32, CPU_DEVICE).build();
        Tensor b = DefaultTensorFactory.getInstance().builder(Shape.of(2, 2), DType.FLOAT32, CPU_DEVICE).build();
        
        var segA = a.storage().handle().segment();
        var segB = b.storage().handle().segment();
        
        // A = [[1, 2], [3, 4]]
        segA.setAtIndex(ValueLayout.JAVA_FLOAT, 0, 1f); segA.setAtIndex(ValueLayout.JAVA_FLOAT, 1, 2f);
        segA.setAtIndex(ValueLayout.JAVA_FLOAT, 2, 3f); segA.setAtIndex(ValueLayout.JAVA_FLOAT, 3, 4f);
        
        // B = [[2, 0], [1, 2]]
        segB.setAtIndex(ValueLayout.JAVA_FLOAT, 0, 2f); segB.setAtIndex(ValueLayout.JAVA_FLOAT, 1, 0f);
        segB.setAtIndex(ValueLayout.JAVA_FLOAT, 2, 1f); segB.setAtIndex(ValueLayout.JAVA_FLOAT, 3, 2f);
        
        Tensor result = a.matmul(b);
        var segR = result.storage().handle().segment();
        
        assertArrayEquals(new long[]{2, 2}, result.shape().dimensions());
        assertEquals(4f, segR.getAtIndex(ValueLayout.JAVA_FLOAT, 0)); // 1*2 + 2*1
        assertEquals(4f, segR.getAtIndex(ValueLayout.JAVA_FLOAT, 1)); // 1*0 + 2*2
        assertEquals(10f, segR.getAtIndex(ValueLayout.JAVA_FLOAT, 2)); // 3*2 + 4*1
        assertEquals(8f, segR.getAtIndex(ValueLayout.JAVA_FLOAT, 3)); // 3*0 + 4*2
    }
}
