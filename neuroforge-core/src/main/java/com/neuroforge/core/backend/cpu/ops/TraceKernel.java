package com.neuroforge.core.backend.cpu.ops;

import com.neuroforge.core.DType;
import com.neuroforge.core.Shape;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.backend.cpu.AbstractCpuKernel;
import com.neuroforge.core.backend.cpu.TensorIterator;
import com.neuroforge.core.impl.DefaultTensorFactory;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

public class TraceKernel extends AbstractCpuKernel {
    @Override public String name() { return "CPU_TRACE"; }

    @Override
    public Tensor execute(com.neuroforge.core.runtime.ExecutionContext context) {
        Tensor[] inputs = context.step().node().operation().inputs();
        Tensor a = inputs[0];
        
        Tensor output = DefaultTensorFactory.getInstance().builder(Shape.scalar(), a.dtype(), a.device()).build();
        MemorySegment outSeg = output.storage().handle().segment();
        
        long n = Math.min(a.shape().dim(0), a.shape().dim(1));
        long stride0 = a.strides().stride(0);
        long stride1 = a.strides().stride(1);
        long offset = a.storageOffset();
        
        MemorySegment aSeg = a.storage().handle().segment();
        DType dtype = a.dtype();
        
        if (dtype == DType.FLOAT32) {
            float sum = 0;
            for(long i=0; i<n; i++) {
                sum += aSeg.getAtIndex(ValueLayout.JAVA_FLOAT, offset + i * stride0 + i * stride1);
            }
            outSeg.setAtIndex(ValueLayout.JAVA_FLOAT, 0, sum);
        } else if (dtype == DType.FLOAT64) {
            double sum = 0;
            for(long i=0; i<n; i++) {
                sum += aSeg.getAtIndex(ValueLayout.JAVA_DOUBLE, offset + i * stride0 + i * stride1);
            }
            outSeg.setAtIndex(ValueLayout.JAVA_DOUBLE, 0, sum);
        }
        
        return output;
    }
    @Override protected void compute(Tensor[] inputs, Tensor output) {}
}
