package com.neuroforge.data.transforms;
import com.neuroforge.core.api.Tensor;
public interface Transform<I, O> {
    O apply(I input);
}
