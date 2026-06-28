package com.neuroforge.core.api;

import com.neuroforge.core.Shape;
import com.neuroforge.core.DType;

public interface TensorFactory {
    Tensor zeros(Shape shape, DType dtype, Device device);
    Tensor ones(Shape shape, DType dtype, Device device);
    Tensor randn(Shape shape, DType dtype, Device device);
}
