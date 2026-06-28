package com.neuroforge.core.backend.cpu.ops;

import com.neuroforge.core.DType;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.backend.cpu.AbstractCpuKernel;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

public class NegateKernel extends AbstractCpuKernel {
    @Override
    public String name() { return "CPU_NEGATE"; }

    @Override
    protected void compute(Tensor[] inputs, Tensor output) {
        java.lang.foreign.MemorySegment outSeg = output.storage().handle().segment();
        java.lang.foreign.MemorySegment aSeg = inputs[0].storage().handle().segment();
        
        com.neuroforge.core.DType dtype = output.dtype();
        com.neuroforge.core.backend.cpu.TensorIterator itOut = new com.neuroforge.core.backend.cpu.TensorIterator(output);
        com.neuroforge.core.backend.cpu.TensorIterator itA = new com.neuroforge.core.backend.cpu.TensorIterator(inputs[0]);

        if (dtype == com.neuroforge.core.DType.FLOAT32) {
            while (itOut.hasNext()) {
                outSeg.setAtIndex(java.lang.foreign.ValueLayout.JAVA_FLOAT, itOut.nextOffset(), 
                    -aSeg.getAtIndex(java.lang.foreign.ValueLayout.JAVA_FLOAT, itA.nextOffset()));
            }
        } else if (dtype == com.neuroforge.core.DType.FLOAT64) {
            while (itOut.hasNext()) {
                outSeg.setAtIndex(java.lang.foreign.ValueLayout.JAVA_DOUBLE, itOut.nextOffset(), 
                    -aSeg.getAtIndex(java.lang.foreign.ValueLayout.JAVA_DOUBLE, itA.nextOffset()));
            }
        } else if (dtype == com.neuroforge.core.DType.INT32) {
            while (itOut.hasNext()) {
                outSeg.setAtIndex(java.lang.foreign.ValueLayout.JAVA_INT, itOut.nextOffset(), 
                    -aSeg.getAtIndex(java.lang.foreign.ValueLayout.JAVA_INT, itA.nextOffset()));
            }
        } else if (dtype == com.neuroforge.core.DType.INT64) {
            while (itOut.hasNext()) {
                outSeg.setAtIndex(java.lang.foreign.ValueLayout.JAVA_LONG, itOut.nextOffset(), 
                    -aSeg.getAtIndex(java.lang.foreign.ValueLayout.JAVA_LONG, itA.nextOffset()));
            }
        } else {
            throw new IllegalArgumentException("Unsupported dtype");
        }
    }

}
