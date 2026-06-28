package com.neuroforge.core.autograd;
import com.neuroforge.core.api.Tensor;
import java.util.List;

public interface GradientNode {
    String name();
    Tensor[] apply(Tensor[] gradOutputs);
    List<GradientEdge> nextEdges();
}
