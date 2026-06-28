package com.neuroforge.core.backend.cpu.ops;

import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.backend.cpu.AbstractCpuKernel;

@SuppressWarnings("preview")
public class SubtractKernel extends AbstractCpuKernel {
    @Override
    public String name() { return "CPU_SUBTRACT"; }

    @Override
    protected void compute(Tensor[] inputs, Tensor output) {
        java.lang.foreign.MemorySegment outSeg = output.storage().handle().segment();
        java.lang.foreign.MemorySegment aSeg = inputs[0].storage().handle().segment();
        java.lang.foreign.MemorySegment bSeg = inputs[1].storage().handle().segment();
        
        com.neuroforge.core.DType dtype = output.dtype();
        com.neuroforge.core.backend.cpu.TensorIterator itOut = new com.neuroforge.core.backend.cpu.TensorIterator(output);
        com.neuroforge.core.backend.cpu.TensorIterator itA = new com.neuroforge.core.backend.cpu.TensorIterator(inputs[0]);
        com.neuroforge.core.backend.cpu.TensorIterator itB = new com.neuroforge.core.backend.cpu.TensorIterator(inputs[1]);

        if (dtype == com.neuroforge.core.DType.FLOAT32) {
            while (itOut.hasNext()) {
                outSeg.setAtIndex(java.lang.foreign.ValueLayout.JAVA_FLOAT, itOut.nextOffset(), 
                    aSeg.getAtIndex(java.lang.foreign.ValueLayout.JAVA_FLOAT, itA.nextOffset()) - 
                    bSeg.getAtIndex(java.lang.foreign.ValueLayout.JAVA_FLOAT, itB.nextOffset()));
            }
        } else if (dtype == com.neuroforge.core.DType.FLOAT64) {
            while (itOut.hasNext()) {
                outSeg.setAtIndex(java.lang.foreign.ValueLayout.JAVA_DOUBLE, itOut.nextOffset(), 
                    aSeg.getAtIndex(java.lang.foreign.ValueLayout.JAVA_DOUBLE, itA.nextOffset()) - 
                    bSeg.getAtIndex(java.lang.foreign.ValueLayout.JAVA_DOUBLE, itB.nextOffset()));
            }
        } else if (dtype == com.neuroforge.core.DType.INT32) {
            while (itOut.hasNext()) {
                outSeg.setAtIndex(java.lang.foreign.ValueLayout.JAVA_INT, itOut.nextOffset(), 
                    aSeg.getAtIndex(java.lang.foreign.ValueLayout.JAVA_INT, itA.nextOffset()) - 
                    bSeg.getAtIndex(java.lang.foreign.ValueLayout.JAVA_INT, itB.nextOffset()));
            }
        } else if (dtype == com.neuroforge.core.DType.INT64) {
            while (itOut.hasNext()) {
                outSeg.setAtIndex(java.lang.foreign.ValueLayout.JAVA_LONG, itOut.nextOffset(), 
                    aSeg.getAtIndex(java.lang.foreign.ValueLayout.JAVA_LONG, itA.nextOffset()) - 
                    bSeg.getAtIndex(java.lang.foreign.ValueLayout.JAVA_LONG, itB.nextOffset()));
            }
        } else {
            throw new IllegalArgumentException("Unsupported dtype");
        }
    }

}
