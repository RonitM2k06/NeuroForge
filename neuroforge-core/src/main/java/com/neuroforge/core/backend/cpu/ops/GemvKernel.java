package com.neuroforge.core.backend.cpu.ops;

import com.neuroforge.core.DType;
import com.neuroforge.core.Shape;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.backend.cpu.AbstractCpuKernel;
import com.neuroforge.core.impl.DefaultTensorFactory;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

@SuppressWarnings("preview")
public class GemvKernel extends AbstractCpuKernel {
    @Override public String name() { return "CPU_GEMV"; }

    @Override
    public Tensor execute(com.neuroforge.core.runtime.ExecutionContext context) {
        Tensor[] inputs = context.step().node().operation().inputs();
        Tensor A = inputs[0];
        Tensor x = inputs[1];
        
        long m = A.shape().dim(0);
        long n = A.shape().dim(1);
        
        Tensor output = DefaultTensorFactory.getInstance().builder(Shape.of(m), A.dtype(), A.device()).build();
        MemorySegment outSeg = output.storage().handle().segment();
        
        Tensor contigA = A.isContiguous() ? A : A.contiguous();
        Tensor contigX = x.isContiguous() ? x : x.contiguous();
        MemorySegment aSeg = contigA.storage().handle().segment();
        MemorySegment xSeg = contigX.storage().handle().segment();
        
        DType dtype = A.dtype();
        if (dtype == DType.FLOAT32) {
            for (long i = 0; i < m; i++) {
                float sum = 0;
                for (long j = 0; j < n; j++) {
                    sum += aSeg.getAtIndex(ValueLayout.JAVA_FLOAT, i * n + j) * 
                           xSeg.getAtIndex(ValueLayout.JAVA_FLOAT, j);
                }
                outSeg.setAtIndex(ValueLayout.JAVA_FLOAT, i, sum);
            }
        } else if (dtype == DType.FLOAT64) {
            for (long i = 0; i < m; i++) {
                double sum = 0;
                for (long j = 0; j < n; j++) {
                    sum += aSeg.getAtIndex(ValueLayout.JAVA_DOUBLE, i * n + j) * 
                           xSeg.getAtIndex(ValueLayout.JAVA_DOUBLE, j);
                }
                outSeg.setAtIndex(ValueLayout.JAVA_DOUBLE, i, sum);
            }
        } else {
            throw new UnsupportedOperationException();
        }
        return output;
    }
    @Override protected void compute(Tensor[] inputs, Tensor output) {}
}
