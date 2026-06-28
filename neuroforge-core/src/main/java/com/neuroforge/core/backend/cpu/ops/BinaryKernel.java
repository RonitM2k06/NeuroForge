package com.neuroforge.core.backend.cpu.ops;

import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.runtime.ExecutionContext;
import java.util.function.BiFunction;

import com.neuroforge.core.backend.cpu.AbstractCpuKernel;

public class BinaryKernel extends AbstractCpuKernel {
    private final String name;
    private final BiFunction<Float, Float, Float> op;
    public BinaryKernel(String name, BiFunction<Float, Float, Float> op) {
        this.name = name;
        this.op = op;
    }
    @Override public String name() { return name; }
    
    @Override
    protected void compute(Tensor[] inputs, Tensor output) {
        java.lang.foreign.MemorySegment outSeg = output.storage().handle().segment();
        java.lang.foreign.MemorySegment aSeg = inputs[0].storage().handle().segment();
        java.lang.foreign.MemorySegment bSeg = inputs[1].storage().handle().segment();
        
        com.neuroforge.core.backend.cpu.TensorIterator itOut = new com.neuroforge.core.backend.cpu.TensorIterator(output);
        com.neuroforge.core.backend.cpu.TensorIterator itA = new com.neuroforge.core.backend.cpu.TensorIterator(inputs[0]);
        com.neuroforge.core.backend.cpu.TensorIterator itB = new com.neuroforge.core.backend.cpu.TensorIterator(inputs[1]);

        while (itOut.hasNext()) {
            float a = aSeg.getAtIndex(java.lang.foreign.ValueLayout.JAVA_FLOAT, itA.nextOffset());
            float b = bSeg.getAtIndex(java.lang.foreign.ValueLayout.JAVA_FLOAT, itB.nextOffset());
            outSeg.setAtIndex(java.lang.foreign.ValueLayout.JAVA_FLOAT, itOut.nextOffset(), op.apply(a, b));
        }
    }
}
