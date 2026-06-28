package com.neuroforge.data.transforms;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.impl.DefaultTensorFactory;
import com.neuroforge.core.Shape;
import java.lang.foreign.ValueLayout;

public class Normalize implements Transform<Tensor, Tensor> {
    private final float mean, std;
    public Normalize(float mean, float std) { this.mean = mean; this.std = std; }
    @Override public Tensor apply(Tensor input) {
        Tensor mT = DefaultTensorFactory.getInstance().builder(Shape.scalar(), input.dtype(), input.device()).build();
        mT.storage().handle().segment().setAtIndex(ValueLayout.JAVA_FLOAT, 0, mean);
        
        Tensor sT = DefaultTensorFactory.getInstance().builder(Shape.scalar(), input.dtype(), input.device()).build();
        sT.storage().handle().segment().setAtIndex(ValueLayout.JAVA_FLOAT, 0, std);
        
        return input.sub(mT).div(sT);
    }
}
