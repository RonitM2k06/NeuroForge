package com.neuroforge.core.autograd.functions;
import com.neuroforge.core.autograd.*;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.Shape;
import java.util.List;

public class SumBackward implements GradientNode {
    private final List<GradientEdge> edges;
    private final Shape shape;
    public SumBackward(List<GradientEdge> edges, Shape shape) { this.edges = edges; this.shape = shape; }
    @Override public String name() { return "SumBackward"; }
    @Override public List<GradientEdge> nextEdges() { return edges; }
    @Override public Tensor[] apply(Tensor[] gradOutputs) {
        return new Tensor[]{ gradOutputs[0].expand(shape.dimensions()) };
    }
}
