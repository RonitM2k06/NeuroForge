package com.neuroforge.nn.modules;
import com.neuroforge.nn.Module;
import com.neuroforge.core.api.Tensor;

public class Flatten extends Module {
    public Tensor forward(Tensor x) {
        if (x.shape().rank() <= 1) return x;
        long batchSize = x.shape().dim(0);
        long rest = x.shape().size() / batchSize;
        return x.reshape(batchSize, rest);
    }
}
