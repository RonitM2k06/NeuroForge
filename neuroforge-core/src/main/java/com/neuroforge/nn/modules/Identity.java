package com.neuroforge.nn.modules;
import com.neuroforge.nn.Module;
import com.neuroforge.core.api.Tensor;

public class Identity extends Module {
    public Tensor forward(Tensor x) { return x; }
}
