package com.neuroforge.nn.optim;
import com.neuroforge.nn.Parameter;
import com.neuroforge.core.api.Tensor;
import java.util.*;

public class SGD extends Optimizer {
    private final float momentum;
    public SGD(List<Parameter> params, float lr) { this(params, lr, 0.0f); }
    public SGD(List<Parameter> params, float lr, float momentum) {
        super(params, lr);
        this.momentum = momentum;
    }
    
    @Override public void step() {
        for (Parameter p : params) {
            Tensor grad = p.data().grad();
            if (grad == null) continue;
            
            // To emulate scalar mul without a kernel, we can't easily mul(0.01) unless we create a scalar tensor
            // Wait, I can create scalar tensor!
            Tensor lrTensor = com.neuroforge.core.impl.DefaultTensorFactory.getInstance()
                .builder(com.neuroforge.core.Shape.scalar(), p.data().dtype(), p.data().device()).build();
            lrTensor.storage().handle().segment().setAtIndex(java.lang.foreign.ValueLayout.JAVA_FLOAT, 0, lr);
            
            Tensor update = grad.mul(lrTensor);
            
            // In-place update to preserve leaf tensor status
            java.lang.foreign.MemorySegment pSeg = p.data().storage().handle().segment();
            java.lang.foreign.MemorySegment uSeg = update.storage().handle().segment();
            long size = p.data().shape().size();
            for (long i = 0; i < size; i++) {
                float val = pSeg.getAtIndex(java.lang.foreign.ValueLayout.JAVA_FLOAT, i);
                float uVal = uSeg.getAtIndex(java.lang.foreign.ValueLayout.JAVA_FLOAT, i);
                pSeg.setAtIndex(java.lang.foreign.ValueLayout.JAVA_FLOAT, i, val - uVal);
            }
        }
    }
}
