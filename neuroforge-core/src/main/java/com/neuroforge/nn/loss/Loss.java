package com.neuroforge.nn.loss;
import com.neuroforge.core.api.Tensor;
public abstract class Loss {
    public abstract Tensor forward(Tensor preds, Tensor targets);
}
