package com.neuroforge.core.backend.cpu.ops;

import com.neuroforge.core.DType;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.backend.cpu.AbstractCpuKernel;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

public class EyeKernel extends AbstractCpuKernel {
    @Override public String name() { return "CPU_EYE"; }

    @Override
    protected void compute(Tensor[] inputs, Tensor output) {
        MemorySegment outSeg = output.storage().handle().segment();
        DType dtype = output.dtype();
        long n = Math.min(output.shape().dim(0), output.shape().dim(1));
        long cols = output.shape().dim(1);
        
        outSeg.fill((byte)0); // clear memory first
        
        if (dtype == DType.FLOAT32) {
            for(long i=0; i<n; i++) {
                outSeg.setAtIndex(ValueLayout.JAVA_FLOAT, i * cols + i, 1.0f);
            }
        } else if (dtype == DType.FLOAT64) {
            for(long i=0; i<n; i++) {
                outSeg.setAtIndex(ValueLayout.JAVA_DOUBLE, i * cols + i, 1.0);
            }
        } else {
            throw new UnsupportedOperationException();
        }
    }
}
