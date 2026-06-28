package com.neuroforge.core.autograd.functions;
import com.neuroforge.core.autograd.*;
import com.neuroforge.core.api.Tensor;
import java.util.List;

public class CopyBackward implements GradientNode {
    private final List<GradientEdge> edges;
    public CopyBackward(List<GradientEdge> edges) { this.edges = edges; }
    @Override public String name() { return "CopyBackward"; }
    @Override public List<GradientEdge> nextEdges() { return edges; }
    @Override public Tensor[] apply(Tensor[] gradOutputs) {
        return new Tensor[]{ gradOutputs[0] };
    }
}
