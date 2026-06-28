package com.neuroforge.nn.modules;
import com.neuroforge.nn.Module;
import com.neuroforge.nn.*;
import com.neuroforge.core.api.Tensor;

public class Sequential extends Module {
    private final ModuleList layers;
    
    public Sequential(Module... mods) {
        this.layers = new ModuleList(mods);
    }
    
    public Tensor forward(Tensor x) {
        Tensor out = x;
        for (int i=0; i<layers.size(); i++) {
            try {
                java.lang.reflect.Method m = layers.get(i).getClass().getMethod("forward", Tensor.class);
                out = (Tensor) m.invoke(layers.get(i), out);
            } catch (Exception e) {
                throw new RuntimeException(e);
            }
        }
        return out;
    }
}
