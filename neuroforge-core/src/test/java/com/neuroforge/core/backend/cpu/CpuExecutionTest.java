package com.neuroforge.core.backend.cpu;

import com.neuroforge.core.DType;
import com.neuroforge.core.Shape;
import com.neuroforge.core.api.Device;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.impl.DefaultTensorFactory;
import org.junit.jupiter.api.Test;

import java.lang.foreign.ValueLayout;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class CpuExecutionTest {
    
    // Minimal mock device for CPU tests
    static final Device CPU_DEVICE = new Device() {
        @Override public String name() { return "CPU"; }
        @Override public int id() { return 0; }
        @Override public com.neuroforge.core.api.MemoryManager memoryManager() {
            return new com.neuroforge.core.storage.panama.PanamaMemoryManager(this);
        }
        @Override public void synchronize() {}
    };

    @Test
    void testEndToEndAddOperation() {
        // Create inputs
        Shape shape = Shape.of(4);
        Tensor a = DefaultTensorFactory.getInstance().builder(shape, DType.FLOAT32, CPU_DEVICE).build();
        Tensor b = DefaultTensorFactory.getInstance().builder(shape, DType.FLOAT32, CPU_DEVICE).build();

        // Fill memory with values manually
        var segA = a.storage().handle().segment();
        var segB = b.storage().handle().segment();
        
        for (int i = 0; i < 4; i++) {
            segA.setAtIndex(ValueLayout.JAVA_FLOAT, i, 1.5f);
            segB.setAtIndex(ValueLayout.JAVA_FLOAT, i, 2.5f);
        }

        // Execute ADD via the complete pipeline: EagerExecutor -> Builder -> Graph -> Planner -> Dispatcher -> Kernel
        Tensor result = a.add(b);

        // Verify result
        var segR = result.storage().handle().segment();
        for (int i = 0; i < 4; i++) {
            assertEquals(4.0f, segR.getAtIndex(ValueLayout.JAVA_FLOAT, i), 0.0001);
        }
    }
}
