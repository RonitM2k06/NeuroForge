package com.neuroforge.data;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.impl.DefaultTensorFactory;
import com.neuroforge.core.Shape;
import java.util.List;
import java.lang.foreign.MemorySegment;

public class CollateFunction {
    public static Tensor[] collateTensors(List<Tensor[]> batch) {
        int batchSize = batch.size();
        int numOutputs = batch.get(0).length;
        Tensor[] collated = new Tensor[numOutputs];
        
        for (int i=0; i<numOutputs; i++) {
            Tensor first = batch.get(0)[i];
            long[] dims = first.shape().dimensions();
            long[] newDims = new long[dims.length + 1];
            newDims[0] = batchSize;
            System.arraycopy(dims, 0, newDims, 1, dims.length);
            
            Tensor stacked = DefaultTensorFactory.getInstance().builder(Shape.of(newDims), first.dtype(), first.device()).build();
            long itemBytes = first.shape().size() * (first.dtype() == com.neuroforge.core.DType.FLOAT32 ? 4 : 8);
            
            MemorySegment dst = stacked.storage().handle().segment();
            for (int b=0; b<batchSize; b++) {
                Tensor item = batch.get(b)[i];
                MemorySegment src = item.storage().handle().segment();
                MemorySegment.copy(src, 0, dst, b * itemBytes, itemBytes);
            }
            collated[i] = stacked;
        }
        return collated;
    }
}
