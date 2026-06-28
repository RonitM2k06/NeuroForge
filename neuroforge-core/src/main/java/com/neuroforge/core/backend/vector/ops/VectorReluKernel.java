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

public class VectorReluKernel extends AbstractCpuKernel {
    private static final VectorSpecies<Float> SPECIES = FloatVector.SPECIES_PREFERRED;
    
    @Override public String name() { return "VECTOR_RELU"; }
    
    @Override public Tensor execute(ExecutionContext context) {
        Tensor a = context.step().node().operation().inputs()[0];
        Tensor output = DefaultTensorFactory.getInstance().builder(a.shape(), a.dtype(), a.device()).build();
        MemorySegment aSeg = a.storage().handle().segment();
        MemorySegment oSeg = output.storage().handle().segment();
        
        if (a.dtype() == DType.FLOAT32 && a.isContiguous()) {
            long size = a.shape().size();
            long i = 0;
            int upperBound = SPECIES.loopBound((int)size);
            for (; i < upperBound; i += SPECIES.length()) {
                FloatVector va = FloatVector.fromMemorySegment(SPECIES, aSeg, i * 4, java.nio.ByteOrder.nativeOrder());
                FloatVector zeros = FloatVector.zero(SPECIES);
                va.max(zeros).intoMemorySegment(oSeg, i * 4, java.nio.ByteOrder.nativeOrder());
            }
            for (; i < size; i++) {
                oSeg.setAtIndex(ValueLayout.JAVA_FLOAT, i, Math.max(0, aSeg.getAtIndex(ValueLayout.JAVA_FLOAT, i)));
            }
        }
        return output;
    }
    @Override protected void compute(Tensor[] inputs, Tensor output) {}
}
