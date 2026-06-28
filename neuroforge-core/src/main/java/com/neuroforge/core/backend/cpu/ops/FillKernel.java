package com.neuroforge.core.backend.cpu.ops;

import com.neuroforge.core.DType;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.backend.cpu.AbstractCpuKernel;
import com.neuroforge.core.backend.cpu.TensorIterator;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

public class FillKernel extends AbstractCpuKernel {
    @Override
    public String name() { return "CPU_FILL"; }

    @Override
    protected void compute(Tensor[] inputs, Tensor output) {
        MemorySegment outSeg = output.storage().handle().segment();
        DType dtype = output.dtype();
        TensorIterator itOut = new TensorIterator(output);

        if (dtype == DType.FLOAT32) {
            while (itOut.hasNext()) {
                outSeg.setAtIndex(ValueLayout.JAVA_FLOAT, itOut.nextOffset(), 0.0f);
            }
        } else if (dtype == DType.FLOAT64) {
            while (itOut.hasNext()) {
                outSeg.setAtIndex(ValueLayout.JAVA_DOUBLE, itOut.nextOffset(), 0.0);
            }
        } else if (dtype == DType.INT32) {
            while (itOut.hasNext()) {
                outSeg.setAtIndex(ValueLayout.JAVA_INT, itOut.nextOffset(), 0);
            }
        } else if (dtype == DType.INT64) {
            while (itOut.hasNext()) {
                outSeg.setAtIndex(ValueLayout.JAVA_LONG, itOut.nextOffset(), 0L);
            }
        } else {
            throw new IllegalArgumentException("Unsupported dtype");
        }
    }
}
