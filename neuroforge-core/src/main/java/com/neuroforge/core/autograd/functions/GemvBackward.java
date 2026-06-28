package com.neuroforge.core.autograd.functions;
import com.neuroforge.core.autograd.*;
import com.neuroforge.core.api.Tensor;
import java.util.List;

public class GemvBackward implements GradientNode {
    private final List<GradientEdge> edges;
    private final Tensor a;
    private final Tensor b;
    public GemvBackward(List<GradientEdge> edges, Tensor a, Tensor b) { this.edges = edges; this.a = a; this.b = b; }
    @Override public String name() { return "GemvBackward"; }
    @Override public List<GradientEdge> nextEdges() { return edges; }
    @Override public Tensor[] apply(Tensor[] gradOutputs) {
        Tensor dz = gradOutputs[0];
        // dz: (m)
        // a: (m, n)
        // b: (n)
        // da = outer(dz, b)
        // db = a^T @ dz
        Tensor da = dz.unsqueeze(1).matmul(b.unsqueeze(0));
        Tensor db = a.transpose(0, 1).mv(dz);
        return new Tensor[]{da, db};
    }
}
