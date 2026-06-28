package com.neuroforge.core.autograd.functions;
import com.neuroforge.core.autograd.*;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.Shape;
import com.neuroforge.core.impl.DefaultTensorFactory;
import java.util.List;

@SuppressWarnings("preview")
public class MeanBackward implements GradientNode {
    private final List<GradientEdge> edges;
    private final Shape shape;
    public MeanBackward(List<GradientEdge> edges, Shape shape) { this.edges = edges; this.shape = shape; }
    @Override public String name() { return "MeanBackward"; }
    @Override public List<GradientEdge> nextEdges() { return edges; }
    @Override public Tensor[] apply(Tensor[] gradOutputs) {
        Tensor dz = gradOutputs[0];
        long size = shape.size();
        Tensor countTensor = DefaultTensorFactory.getInstance().builder(Shape.scalar(), dz.dtype(), dz.device()).build();
        countTensor.storage().handle().segment().setAtIndex(java.lang.foreign.ValueLayout.JAVA_FLOAT, 0, (float)size);
        
        return new Tensor[]{ dz.div(countTensor).expand(shape.dimensions()) };
    }
}
