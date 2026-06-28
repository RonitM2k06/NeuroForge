package com.neuroforge.core.backend.cpu.ops;

import com.neuroforge.core.DType;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.backend.cpu.AbstractCpuKernel;
import com.neuroforge.core.backend.cpu.TensorIterator;
import com.neuroforge.core.impl.DefaultTensorFactory;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

public class UnaryKernel extends AbstractCpuKernel {
    private final String name;
    private final java.util.function.DoubleUnaryOperator op;

    public UnaryKernel(String name, java.util.function.DoubleUnaryOperator op) {
        this.name = name; this.op = op;
    }

    @Override public String name() { return name; }

    @Override
    public Tensor execute(com.neuroforge.core.runtime.ExecutionContext context) {
        Tensor a = context.step().node().operation().inputs()[0];
        Tensor output = DefaultTensorFactory.getInstance().builder(a.shape(), a.dtype(), a.device()).build();
        MemorySegment outSeg = output.storage().handle().segment();
        MemorySegment aSeg = a.storage().handle().segment();
        
        TensorIterator itA = new TensorIterator(a);
        TensorIterator itOut = new TensorIterator(output);
        
        if (a.dtype() == DType.FLOAT32) {
            while(itA.hasNext()) {
                float val = aSeg.getAtIndex(ValueLayout.JAVA_FLOAT, itA.nextOffset());
                outSeg.setAtIndex(ValueLayout.JAVA_FLOAT, itOut.nextOffset(), (float)op.applyAsDouble(val));
            }
        } else {
            while(itA.hasNext()) {
                double val = aSeg.getAtIndex(ValueLayout.JAVA_DOUBLE, itA.nextOffset());
                outSeg.setAtIndex(ValueLayout.JAVA_DOUBLE, itOut.nextOffset(), op.applyAsDouble(val));
            }
        }
        return output;
    }
    @Override protected void compute(Tensor[] inputs, Tensor output) {}
}
