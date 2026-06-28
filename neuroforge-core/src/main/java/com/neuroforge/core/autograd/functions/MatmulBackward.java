package com.neuroforge.core.autograd.functions;
import com.neuroforge.core.autograd.*;
import com.neuroforge.core.api.Tensor;
import java.util.List;

public class MatmulBackward implements GradientNode {
    private final List<GradientEdge> edges;
    private final Tensor a;
    private final Tensor b;
    public MatmulBackward(List<GradientEdge> edges, Tensor a, Tensor b) { this.edges = edges; this.a = a; this.b = b; }
    @Override public String name() { return "MatmulBackward"; }
    @Override public List<GradientEdge> nextEdges() { return edges; }
    @Override public Tensor[] apply(Tensor[] gradOutputs) {
        Tensor dz = gradOutputs[0];
        Tensor da = dz.matmul(b.transpose(b.shape().rank()-2, b.shape().rank()-1));
        Tensor db = a.transpose(a.shape().rank()-2, a.shape().rank()-1).matmul(dz);
        return new Tensor[]{da, db};
    }
}
