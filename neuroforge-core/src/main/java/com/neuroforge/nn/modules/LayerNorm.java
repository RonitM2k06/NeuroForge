package com.neuroforge.nn.modules;
import com.neuroforge.nn.Module;
import com.neuroforge.nn.*;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.impl.DefaultTensorFactory;
import com.neuroforge.core.Shape;
import com.neuroforge.core.DType;
import com.neuroforge.core.api.Device;

public class LayerNorm extends Module {
    public Parameter weight;
    public Parameter bias;
    public final float eps;
    
    public LayerNorm(int normalizedShape, float eps, Device device) {
        this.eps = eps;
        Tensor w = DefaultTensorFactory.getInstance().builder(Shape.of(normalizedShape), DType.FLOAT32, device).fill(1.0f).build();
        Tensor b = DefaultTensorFactory.getInstance().builder(Shape.of(normalizedShape), DType.FLOAT32, device).fill(0.0f).build();
        this.weight = new Parameter(w);
        this.bias = new Parameter(b);
    }
    
    public Tensor forward(Tensor x) {
        return x;
    }
}
