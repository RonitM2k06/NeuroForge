package com.neuroforge.core.autograd;
import com.neuroforge.core.api.Tensor;
import java.util.List;
import java.util.Collections;

public class AccumulateGrad implements GradientNode {
    private final Tensor variable;
    public AccumulateGrad(Tensor variable) { this.variable = variable; }
    @Override public String name() { return "AccumulateGrad"; }
    @Override public List<GradientEdge> nextEdges() { return Collections.emptyList(); }
    @Override public Tensor[] apply(Tensor[] gradOutputs) {
        if (gradOutputs.length > 0 && gradOutputs[0] != null) {
            Tensor currentGrad = variable.grad();
            if (currentGrad == null) {
                variable.setGrad(gradOutputs[0]);
            } else {
                variable.setGrad(currentGrad.add(gradOutputs[0]));
            }
        }
        return new Tensor[0];
    }
}
