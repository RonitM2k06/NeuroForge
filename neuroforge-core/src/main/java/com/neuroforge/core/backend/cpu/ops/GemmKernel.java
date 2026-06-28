package com.neuroforge.core.backend.cpu.ops;

import com.neuroforge.core.DType;
import com.neuroforge.core.Shape;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.backend.cpu.AbstractCpuKernel;
import com.neuroforge.core.impl.DefaultTensorFactory;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

@SuppressWarnings("preview")
public class GemmKernel extends AbstractCpuKernel {
    @Override public String name() { return "CPU_GEMM"; }

    @Override
    public Tensor execute(com.neuroforge.core.runtime.ExecutionContext context) {
        Tensor[] inputs = context.step().node().operation().inputs();
        Tensor a = inputs[0];
        Tensor b = inputs[1];
        
        long[] aDims = a.shape().dimensions();
        long[] bDims = b.shape().dimensions();
        
        // Handle Batched GEMM or standard GEMM
        long[] outDims;
        long m, k, n, batches = 1;
        if (aDims.length == 2 && bDims.length == 2) {
            m = aDims[0];
            k = aDims[1];
            n = bDims[1];
            outDims = new long[]{m, n};
        } else if (aDims.length == 3 && bDims.length == 3) {
            batches = aDims[0];
            m = aDims[1];
            k = aDims[2];
            n = bDims[2];
            outDims = new long[]{batches, m, n};
        } else {
            throw new IllegalArgumentException("Unsupported GEMM shapes");
        }
        
        Tensor output = DefaultTensorFactory.getInstance().builder(Shape.of(outDims), a.dtype(), a.device()).build();
        MemorySegment outSeg = output.storage().handle().segment();
        
        // Ensure A and B are contiguous for simple triple loop (for Phase 10 reference)
        Tensor contigA = a.isContiguous() ? a : a.contiguous();
        Tensor contigB = b.isContiguous() ? b : b.contiguous();
        MemorySegment aSeg = contigA.storage().handle().segment();
        MemorySegment bSeg = contigB.storage().handle().segment();
        
        DType dtype = output.dtype();
        
        if (dtype == DType.FLOAT32) {
            for (long b_idx = 0; b_idx < batches; b_idx++) {
                long bOffset = b_idx * m * k;
                long bOffsetB = b_idx * k * n;
                long bOffsetOut = b_idx * m * n;
                for (long i = 0; i < m; i++) {
                    for (long j = 0; j < n; j++) {
                        float sum = 0;
                        for (long p = 0; p < k; p++) {
                            float valA = aSeg.getAtIndex(ValueLayout.JAVA_FLOAT, bOffset + i * k + p);
                            float valB = bSeg.getAtIndex(ValueLayout.JAVA_FLOAT, bOffsetB + p * n + j);
                            sum += valA * valB;
                        }
                        outSeg.setAtIndex(ValueLayout.JAVA_FLOAT, bOffsetOut + i * n + j, sum);
                    }
                }
            }
        } else if (dtype == DType.FLOAT64) {
            for (long b_idx = 0; b_idx < batches; b_idx++) {
                long bOffset = b_idx * m * k;
                long bOffsetB = b_idx * k * n;
                long bOffsetOut = b_idx * m * n;
                for (long i = 0; i < m; i++) {
                    for (long j = 0; j < n; j++) {
                        double sum = 0;
                        for (long p = 0; p < k; p++) {
                            double valA = aSeg.getAtIndex(ValueLayout.JAVA_DOUBLE, bOffset + i * k + p);
                            double valB = bSeg.getAtIndex(ValueLayout.JAVA_DOUBLE, bOffsetB + p * n + j);
                            sum += valA * valB;
                        }
                        outSeg.setAtIndex(ValueLayout.JAVA_DOUBLE, bOffsetOut + i * n + j, sum);
                    }
                }
            }
        } else {
            throw new UnsupportedOperationException("GEMM only supports FLOAT32/64 in Phase 10");
        }
        
        return output;
    }
    
    @Override
    protected void compute(Tensor[] inputs, Tensor output) {}
}
