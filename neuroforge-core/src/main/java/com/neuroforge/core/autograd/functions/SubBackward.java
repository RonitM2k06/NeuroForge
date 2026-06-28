package com.neuroforge.core.autograd.functions;
import com.neuroforge.core.autograd.*;
import com.neuroforge.core.api.Tensor;
import java.util.List;

public class SubBackward implements GradientNode {
    private final List<GradientEdge> edges;
    public SubBackward(List<GradientEdge> edges) { this.edges = edges; }
    @Override public String name() { return "SubBackward"; }
    @Override public List<GradientEdge> nextEdges() { return edges; }
    @Override public Tensor[] apply(Tensor[] gradOutputs) {
        Tensor dz = gradOutputs[0];
        com.neuroforge.core.ir.OperationMetadata meta = new com.neuroforge.core.ir.OperationMetadata(
            com.neuroforge.core.ir.OperationId.generate(), com.neuroforge.core.ir.OperationType.NEGATE, 
            dz.dtype(), dz.device(), "neg"
        );
        Tensor ndz = com.neuroforge.core.impl.EagerExecutor.execute(new com.neuroforge.core.ir.ops.GenericUnaryOperation(meta, dz));
        return new Tensor[]{dz, ndz};
    }
}
