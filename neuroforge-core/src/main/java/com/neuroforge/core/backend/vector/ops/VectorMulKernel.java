package com.neuroforge.core.backend.vector.ops;
import com.neuroforge.core.DType;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.backend.cpu.AbstractCpuKernel;
import com.neuroforge.core.impl.DefaultTensorFactory;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorSpecies;
import com.neuroforge.core.runtime.ExecutionContext;

public class VectorMulKernel extends AbstractCpuKernel {
    private static final VectorSpecies<Float> SPECIES = FloatVector.SPECIES_PREFERRED;
    
    @Override public String name() { return "VECTOR_MUL"; }
    
    @Override public Tensor execute(ExecutionContext context) {
        Tensor[] inputs = context.step().node().operation().inputs();
        Tensor a = inputs[0]; Tensor b = inputs[1];
        Tensor output = DefaultTensorFactory.getInstance().builder(a.shape(), a.dtype(), a.device()).build();
        MemorySegment aSeg = a.storage().handle().segment();
        MemorySegment bSeg = b.storage().handle().segment();
        MemorySegment oSeg = output.storage().handle().segment();
        
        if (a.dtype() == DType.FLOAT32 && a.isContiguous() && b.isContiguous()) {
            long size = a.shape().size();
            long i = 0;
            int upperBound = SPECIES.loopBound((int)size);
            for (; i < upperBound; i += SPECIES.length()) {
                FloatVector va = FloatVector.fromMemorySegment(SPECIES, aSeg, i * 4, java.nio.ByteOrder.nativeOrder());
                FloatVector vb = FloatVector.fromMemorySegment(SPECIES, bSeg, i * 4, java.nio.ByteOrder.nativeOrder());
                va.mul(vb).intoMemorySegment(oSeg, i * 4, java.nio.ByteOrder.nativeOrder());
            }
            for (; i < size; i++) {
                oSeg.setAtIndex(ValueLayout.JAVA_FLOAT, i, aSeg.getAtIndex(ValueLayout.JAVA_FLOAT, i) * bSeg.getAtIndex(ValueLayout.JAVA_FLOAT, i));
            }
        } else {
             // simplified broadcast fallback
             com.neuroforge.core.backend.cpu.ops.BinaryKernel fallback = new com.neuroforge.core.backend.cpu.ops.BinaryKernel("FALLBACK", (x,y)->x*y);
             return fallback.execute(context);
        }
        return output;
    }
    @Override protected void compute(Tensor[] inputs, Tensor output) {}
}
