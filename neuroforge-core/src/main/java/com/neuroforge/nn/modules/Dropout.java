package com.neuroforge.nn.modules;
import com.neuroforge.nn.Module;
import com.neuroforge.core.api.Tensor;

public class Dropout extends Module {
    private final float p;
    public Dropout(float p) { this.p = p; }
    public Tensor forward(Tensor x) {
        if (!isTraining() || p == 0.0f) return x;
        return x; // placeholder for Phase 12
    }
}
