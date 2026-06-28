package com.neuroforge.core.autograd.functions;
import com.neuroforge.core.autograd.*;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.impl.DefaultTensorFactory;
import java.util.List;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

public class ReluBackward implements GradientNode {
    private final List<GradientEdge> edges;
    private final Tensor input;
    public ReluBackward(List<GradientEdge> edges, Tensor input) { this.edges = edges; this.input = input; }
    @Override public String name() { return "ReluBackward"; }
    @Override public List<GradientEdge> nextEdges() { return edges; }
    @Override public Tensor[] apply(Tensor[] gradOutputs) {
        Tensor dz = gradOutputs[0];
        Tensor dx = DefaultTensorFactory.getInstance().builder(dz.shape(), dz.dtype(), dz.device()).build();
        MemorySegment xSeg = input.storage().handle().segment();
        MemorySegment dzSeg = dz.storage().handle().segment();
        MemorySegment dxSeg = dx.storage().handle().segment();
        long size = input.shape().size();
        for (long i = 0; i < size; i++) {
            float xVal = xSeg.getAtIndex(ValueLayout.JAVA_FLOAT, i);
            float dzVal = dzSeg.getAtIndex(ValueLayout.JAVA_FLOAT, i);
            dxSeg.setAtIndex(ValueLayout.JAVA_FLOAT, i, xVal > 0 ? dzVal : 0f);
        }
        return new Tensor[]{dx};
    }
}
