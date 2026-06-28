package com.neuroforge.nn.loss;
import com.neuroforge.core.api.Tensor;
public class MAELoss extends Loss {
    @Override public Tensor forward(Tensor preds, Tensor targets) {
        Tensor diff = preds.sub(targets);
        return diff.relu().add(diff.neg().relu()).mean();
    }
}
