package com.neuroforge.core.autograd.functions;
import com.neuroforge.core.autograd.*;
import com.neuroforge.core.api.Tensor;
import java.util.List;

public class DotBackward implements GradientNode {
    private final List<GradientEdge> edges;
    private final Tensor a;
    private final Tensor b;
    public DotBackward(List<GradientEdge> edges, Tensor a, Tensor b) { this.edges = edges; this.a = a; this.b = b; }
    @Override public String name() { return "DotBackward"; }
    @Override public List<GradientEdge> nextEdges() { return edges; }
    @Override public Tensor[] apply(Tensor[] gradOutputs) {
        Tensor dz = gradOutputs[0];
        return new Tensor[]{ b.mul(dz), a.mul(dz) };
    }
}
