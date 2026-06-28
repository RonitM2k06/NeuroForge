package com.neuroforge.core.backend.cpu.ops;

import com.neuroforge.core.DType;
import com.neuroforge.core.Shape;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.backend.cpu.AbstractCpuKernel;
import com.neuroforge.core.backend.cpu.TensorIterator;
import com.neuroforge.core.impl.DefaultTensorFactory;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

public class DotKernel extends AbstractCpuKernel {
    @Override public String name() { return "CPU_DOT"; }

    @Override
    public Tensor execute(com.neuroforge.core.runtime.ExecutionContext context) {
        Tensor[] inputs = context.step().node().operation().inputs();
        Tensor a = inputs[0];
        Tensor b = inputs[1];
        
        Tensor output = DefaultTensorFactory.getInstance().builder(Shape.scalar(), a.dtype(), a.device()).build();
        MemorySegment outSeg = output.storage().handle().segment();
        
        TensorIterator itA = new TensorIterator(a);
        TensorIterator itB = new TensorIterator(b);
        MemorySegment aSeg = a.storage().handle().segment();
        MemorySegment bSeg = b.storage().handle().segment();
        
        DType dtype = a.dtype();
        
        if (dtype == DType.FLOAT32) {
            float sum = 0;
            while (itA.hasNext()) {
                sum += aSeg.getAtIndex(ValueLayout.JAVA_FLOAT, itA.nextOffset()) * 
                       bSeg.getAtIndex(ValueLayout.JAVA_FLOAT, itB.nextOffset());
            }
            outSeg.setAtIndex(ValueLayout.JAVA_FLOAT, 0, sum);
        } else if (dtype == DType.FLOAT64) {
            double sum = 0;
            while (itA.hasNext()) {
                sum += aSeg.getAtIndex(ValueLayout.JAVA_DOUBLE, itA.nextOffset()) * 
                       bSeg.getAtIndex(ValueLayout.JAVA_DOUBLE, itB.nextOffset());
            }
            outSeg.setAtIndex(ValueLayout.JAVA_DOUBLE, 0, sum);
        } else {
            throw new UnsupportedOperationException("DOT only supports FLOAT32/64");
        }
        
        return output;
    }
    
    @Override protected void compute(Tensor[] inputs, Tensor output) {}
}
