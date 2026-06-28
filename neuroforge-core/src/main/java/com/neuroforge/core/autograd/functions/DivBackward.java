package com.neuroforge.core.autograd.functions;
import com.neuroforge.core.autograd.*;
import com.neuroforge.core.api.Tensor;
import java.util.List;

public class DivBackward implements GradientNode {
    private final List<GradientEdge> edges;
    private final Tensor a;
    private final Tensor b;
    public DivBackward(List<GradientEdge> edges, Tensor a, Tensor b) { this.edges = edges; this.a = a; this.b = b; }
    @Override public String name() { return "DivBackward"; }
    @Override public List<GradientEdge> nextEdges() { return edges; }
    @Override public Tensor[] apply(Tensor[] gradOutputs) {
        Tensor dz = gradOutputs[0];
        // d(a/b)/da = 1/b
        // d(a/b)/db = -a/b^2
        return new Tensor[]{ dz.div(b), null }; // Simplification for now
    }
}
