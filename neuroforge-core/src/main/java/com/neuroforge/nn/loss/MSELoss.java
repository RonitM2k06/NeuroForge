package com.neuroforge.nn.loss;
import com.neuroforge.core.api.Tensor;
public class MSELoss extends Loss {
    @Override public Tensor forward(Tensor preds, Tensor targets) {
        Tensor diff = preds.sub(targets);
        Tensor sq = diff.mul(diff);
        return sq.mean();
    }
}
