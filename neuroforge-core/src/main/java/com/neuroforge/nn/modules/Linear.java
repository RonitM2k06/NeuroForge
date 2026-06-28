package com.neuroforge.nn.modules;
import com.neuroforge.nn.Module;
import com.neuroforge.nn.*;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.impl.DefaultTensorFactory;
import com.neuroforge.core.Shape;
import com.neuroforge.core.DType;
import com.neuroforge.core.api.Device;
import java.lang.foreign.ValueLayout;

public class Linear extends Module {
    public Parameter weight;
    public Parameter bias;
    
    public Linear(int inFeatures, int outFeatures, boolean hasBias, Device device) {
        Tensor w = DefaultTensorFactory.getInstance().builder(Shape.of(inFeatures, outFeatures), DType.FLOAT32, device).build();
        var seg = w.storage().handle().segment();
        java.util.Random rnd = new java.util.Random(42 + inFeatures * outFeatures);
        float scale = (float) Math.sqrt(2.0 / (inFeatures + outFeatures));
        for(long i=0; i<inFeatures*outFeatures; i++) {
            seg.setAtIndex(ValueLayout.JAVA_FLOAT, i, (float)rnd.nextGaussian() * scale);
        }
        this.weight = new Parameter(w);
        
        if (hasBias) {
            Tensor b = DefaultTensorFactory.getInstance().builder(Shape.of(outFeatures), DType.FLOAT32, device).build();
            this.bias = new Parameter(b);
        }
    }
    
    public Tensor forward(Tensor x) {
        Tensor out = x.matmul(weight.data());
        if (bias != null) {
            out = out.add(bias.data());
        }
        return out;
    }
}
