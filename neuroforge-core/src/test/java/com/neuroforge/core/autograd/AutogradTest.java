package com.neuroforge.core.autograd;

import com.neuroforge.core.DType;
import com.neuroforge.core.Shape;
import com.neuroforge.core.api.Device;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.impl.DefaultTensorFactory;
import org.junit.jupiter.api.Test;

import java.lang.foreign.ValueLayout;

import static org.junit.jupiter.api.Assertions.*;

class AutogradTest {
    static final Device CPU_DEVICE = new Device() {
        @Override public String name() { return "CPU"; }
        @Override public int id() { return 0; }
        @Override public com.neuroforge.core.api.MemoryManager memoryManager() {
            return new com.neuroforge.core.storage.panama.PanamaMemoryManager(this);
        }
        @Override public void synchronize() {}
    };

    @Test
    void testScalarAutograd() {
        Tensor a = DefaultTensorFactory.getInstance().builder(Shape.scalar(), DType.FLOAT32, CPU_DEVICE).build();
        Tensor b = DefaultTensorFactory.getInstance().builder(Shape.scalar(), DType.FLOAT32, CPU_DEVICE).build();
        
        System.out.println("a: " + a);
        System.out.println("a.storage(): " + a.storage());
        System.out.println("a.storage().handle(): " + a.storage().handle());
        System.out.println("a.storage().handle().segment(): " + a.storage().handle().segment());
        
        a.storage().handle().segment().setAtIndex(ValueLayout.JAVA_FLOAT, 0, 2.0f);
        b.storage().handle().segment().setAtIndex(ValueLayout.JAVA_FLOAT, 0, 3.0f);
        
        a.setRequiresGrad(true);
        b.setRequiresGrad(true);
        
        // z = a * b + a
        Tensor z = a.mul(b).add(a);
        
        assertTrue(z.requiresGrad());
        assertFalse(z.flags().isLeaf());
        
        z.backward();
        
        assertNotNull(a.grad());
        assertNotNull(b.grad());
        
        float gradA = a.grad().storage().handle().segment().getAtIndex(ValueLayout.JAVA_FLOAT, 0);
        float gradB = b.grad().storage().handle().segment().getAtIndex(ValueLayout.JAVA_FLOAT, 0);
        
        // dz/da = b + 1 = 3 + 1 = 4
        // dz/db = a = 2
        assertEquals(4.0f, gradA);
        assertEquals(2.0f, gradB);
    }
    
    @Test
    void testMatmulAutograd() {
        Tensor a = DefaultTensorFactory.getInstance().builder(Shape.of(2, 2), DType.FLOAT32, CPU_DEVICE).build();
        Tensor b = DefaultTensorFactory.getInstance().builder(Shape.of(2, 2), DType.FLOAT32, CPU_DEVICE).build();
        a.setRequiresGrad(true);
        b.setRequiresGrad(true);
        
        Tensor z = a.matmul(b);
        // We need a scalar to backward, trace reduces it
        Tensor loss = z.trace();
        
        loss.backward();
        
        assertNotNull(a.grad());
        assertNotNull(b.grad());
        assertArrayEquals(new long[]{2, 2}, a.grad().shape().dimensions());
        assertArrayEquals(new long[]{2, 2}, b.grad().shape().dimensions());
    }
}
