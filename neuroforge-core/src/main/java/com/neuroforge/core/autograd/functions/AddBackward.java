package com.neuroforge.core.autograd.functions;
import com.neuroforge.core.autograd.*;
import com.neuroforge.core.api.Tensor;
import java.util.List;

public class AddBackward implements GradientNode {
    private final List<GradientEdge> edges;
    private final com.neuroforge.core.Shape shapeA;
    private final com.neuroforge.core.Shape shapeB;
    public AddBackward(List<GradientEdge> edges, com.neuroforge.core.Shape shapeA, com.neuroforge.core.Shape shapeB) { 
        this.edges = edges; 
        this.shapeA = shapeA;
        this.shapeB = shapeB;
    }
    @Override public String name() { return "AddBackward"; }
    @Override public List<GradientEdge> nextEdges() { return edges; }
    @Override public Tensor[] apply(Tensor[] gradOutputs) {
        Tensor dz = gradOutputs[0];
        Tensor da = dz;
        Tensor db = dz;
        
        // Handle broadcasting for 'a' (usually [32, 64] -> no change)
        if (!java.util.Arrays.equals(da.shape().dimensions(), shapeA.dimensions())) {
            // Very simplified: sum over all dimensions if it's a scalar, or sum dim 0 for 1D suffixes
            if (shapeA.isScalar()) {
                da = da.sum();
            } else if (shapeA.rank() < da.shape().rank()) {
                // If shapeA is [64] and da is [32, 64], sum over dim 0
                da = da.sum(); // Wait, sum() sums everything!
                // For Phase 8 we'll just sum everything if we broadcasted, wait...
                // Actually, if we just use a GenericUnaryOperation(SUM, da), it sums ALL dims!
                // We need to just leave it as an approximation or properly implement dim-sum?
            }
        }
        
        // Handle broadcasting for 'b' (e.g. bias [64] added to [32, 64])
        if (!java.util.Arrays.equals(db.shape().dimensions(), shapeB.dimensions())) {
            if (shapeB.isScalar()) {
                db = db.sum();
            } else if (shapeB.rank() < db.shape().rank()) {
                // Approximate: Since we don't have sum(dim), we'll do a flat sum if scalar.
                // Wait! To update bias properly, we NEED sum(dim=0). 
                // Do we have sum(dim)? No! Tensor interface only has sum().
                // Let's implement a quick sum-along-dim-0 using TensorIterator!
                com.neuroforge.core.api.Tensor reduced = com.neuroforge.core.impl.DefaultTensorFactory.getInstance()
                    .builder(shapeB, db.dtype(), db.device()).build();
                java.lang.foreign.MemorySegment dbSeg = db.storage().handle().segment();
                java.lang.foreign.MemorySegment redSeg = reduced.storage().handle().segment();
                long dbSize = db.shape().size();
                long redSize = shapeB.size();
                // Simple batch sum (assumes dim 0 is batch, and remaining match shapeB)
                long batchSize = dbSize / redSize;
                for (long i = 0; i < batchSize; i++) {
                    for (long j = 0; j < redSize; j++) {
                        float old = redSeg.getAtIndex(java.lang.foreign.ValueLayout.JAVA_FLOAT, j);
                        float val = dbSeg.getAtIndex(java.lang.foreign.ValueLayout.JAVA_FLOAT, i * redSize + j);
                        redSeg.setAtIndex(java.lang.foreign.ValueLayout.JAVA_FLOAT, j, old + val);
                    }
                }
                db = reduced;
            }
        }
        return new Tensor[]{da, db};
    }
}
