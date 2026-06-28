package com.neuroforge.core.autograd.functions;
import com.neuroforge.core.autograd.*;
import com.neuroforge.core.api.Tensor;
import java.util.List;

public class MulBackward implements GradientNode {
    private final List<GradientEdge> edges;
    private final Tensor a;
    private final Tensor b;
    public MulBackward(List<GradientEdge> edges, Tensor a, Tensor b) { this.edges = edges; this.a = a; this.b = b; }
    @Override public String name() { return "MulBackward"; }
    @Override public List<GradientEdge> nextEdges() { return edges; }
    @Override public Tensor[] apply(Tensor[] gradOutputs) {
        Tensor dz = gradOutputs[0];
        return new Tensor[]{ dz.mul(b), dz.mul(a) };
    }
}
