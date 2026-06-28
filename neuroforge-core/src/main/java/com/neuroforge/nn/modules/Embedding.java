package com.neuroforge.nn.modules;
import com.neuroforge.nn.Module;
import com.neuroforge.nn.*;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.impl.DefaultTensorFactory;
import com.neuroforge.core.Shape;
import com.neuroforge.core.DType;
import com.neuroforge.core.api.Device;

public class Embedding extends Module {
    public Parameter weight;
    
    public Embedding(int numEmbeddings, int embeddingDim, Device device) {
        Tensor w = DefaultTensorFactory.getInstance().builder(Shape.of(numEmbeddings, embeddingDim), DType.FLOAT32, device).build();
        this.weight = new Parameter(w);
    }
    
    public Tensor forward(Tensor indices) {
        throw new UnsupportedOperationException("Gather not implemented");
    }
}
