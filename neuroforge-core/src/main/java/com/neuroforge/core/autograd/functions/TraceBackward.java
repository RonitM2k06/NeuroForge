package com.neuroforge.core.autograd.functions;
import com.neuroforge.core.autograd.*;
import com.neuroforge.core.api.Tensor;
import java.util.List;
import com.neuroforge.core.impl.DefaultTensorFactory;

public class TraceBackward implements GradientNode {
    private final List<GradientEdge> edges;
    private final Tensor a;
    public TraceBackward(List<GradientEdge> edges, Tensor a) { this.edges = edges; this.a = a; }
    @Override public String name() { return "TraceBackward"; }
    @Override public List<GradientEdge> nextEdges() { return edges; }
    @Override public Tensor[] apply(Tensor[] gradOutputs) {
        Tensor dz = gradOutputs[0]; // scalar
        // Grad is eye(N) * dz
        Tensor eye = DefaultTensorFactory.getInstance().eye(a.shape().dim(0), a.dtype(), a.device());
        return new Tensor[]{ eye.mul(dz) };
    }
}
