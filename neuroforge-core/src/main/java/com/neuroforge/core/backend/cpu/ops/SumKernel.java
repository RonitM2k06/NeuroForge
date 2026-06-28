package com.neuroforge.core.backend.cpu.ops;
import com.neuroforge.core.DType;
import com.neuroforge.core.Shape;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.backend.cpu.AbstractCpuKernel;
import com.neuroforge.core.backend.cpu.TensorIterator;
import com.neuroforge.core.impl.DefaultTensorFactory;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

public class SumKernel extends AbstractCpuKernel {
    @Override public String name() { return "CPU_SUM"; }
    @Override public Tensor execute(com.neuroforge.core.runtime.ExecutionContext context) {
        Tensor a = context.step().node().operation().inputs()[0];
        Tensor output = DefaultTensorFactory.getInstance().builder(Shape.scalar(), a.dtype(), a.device()).build();
        MemorySegment outSeg = output.storage().handle().segment();
        MemorySegment aSeg = a.storage().handle().segment();
        TensorIterator itA = new TensorIterator(a);
        
        if (a.dtype() == DType.FLOAT32) {
            float sum = 0;
            while(itA.hasNext()) sum += aSeg.getAtIndex(ValueLayout.JAVA_FLOAT, itA.nextOffset());
            outSeg.setAtIndex(ValueLayout.JAVA_FLOAT, 0, sum);
        }
        return output;
    }
    @Override protected void compute(Tensor[] inputs, Tensor output) {}
}
