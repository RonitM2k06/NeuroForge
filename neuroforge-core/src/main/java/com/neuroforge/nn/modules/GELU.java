package com.neuroforge.nn.modules;
import com.neuroforge.nn.Module;
import com.neuroforge.core.api.Tensor;

public class GELU extends Module {
    public Tensor forward(Tensor x) { return x.gelu(); }
}
