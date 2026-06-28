package com.neuroforge.core.backend.vector.ops;
import com.neuroforge.core.DType;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.backend.cpu.AbstractCpuKernel;
import com.neuroforge.core.impl.DefaultTensorFactory;
import com.neuroforge.core.Shape;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorSpecies;
import com.neuroforge.core.runtime.ExecutionContext;

public class VectorGemmKernel extends AbstractCpuKernel {
    private static final VectorSpecies<Float> SPECIES = FloatVector.SPECIES_PREFERRED;
    
    @Override public String name() { return "VECTOR_GEMM"; }
    
    @Override public Tensor execute(ExecutionContext context) {
        Tensor[] inputs = context.step().node().operation().inputs();
        Tensor a = inputs[0]; Tensor b = inputs[1];
        
        // M x K @ K x N -> M x N
        int M = (int)a.shape().dim(0);
        int K = (int)a.shape().dim(1);
        int N = (int)b.shape().dim(1);
        
        Tensor output = DefaultTensorFactory.getInstance().builder(Shape.of(M, N), a.dtype(), a.device()).build();
        MemorySegment aSeg = a.storage().handle().segment();
        MemorySegment bSeg = b.storage().handle().segment();
        MemorySegment oSeg = output.storage().handle().segment();
        
        if (a.dtype() == DType.FLOAT32 && a.isContiguous() && b.isContiguous()) {
            for (int i = 0; i < M; i++) {
                for (int k = 0; k < K; k++) {
                    float valA = aSeg.getAtIndex(ValueLayout.JAVA_FLOAT, i * K + k);
                    FloatVector vA = FloatVector.broadcast(SPECIES, valA);
                    
                    for (int j = 0; j < N; j += SPECIES.length()) {
                        var mask = SPECIES.indexInRange(j, N);
                        long offsetB = (long)(k * N + j) * 4L;
                        long offsetO = (long)(i * N + j) * 4L;
                        FloatVector vB = FloatVector.fromMemorySegment(SPECIES, bSeg, offsetB, java.nio.ByteOrder.nativeOrder(), mask);
                        FloatVector vOut = FloatVector.fromMemorySegment(SPECIES, oSeg, offsetO, java.nio.ByteOrder.nativeOrder(), mask);
                        
                        vOut = vOut.add(vA.mul(vB, mask), mask);
                        vOut.intoMemorySegment(oSeg, offsetO, java.nio.ByteOrder.nativeOrder(), mask);
                    }
                }
            }
        }
        return output;
    }
    @Override protected void compute(Tensor[] inputs, Tensor output) {}
}
