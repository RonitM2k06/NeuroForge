package com.neuroforge.core.impl;

import com.neuroforge.core.*;
import com.neuroforge.core.api.Device;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.api.TensorBuilder;

/**
 * Concrete builder for Tensor construction.
 */
public final class DefaultTensorBuilder implements TensorBuilder {
    private boolean requiresGrad = false;
    private final Shape shape;
    private final DType dtype;
    private final Device device;
    
    DefaultTensorBuilder(Shape shape, DType dtype, Device device) {
        this.shape = shape;
        this.dtype = dtype;
        this.device = device;
    }

    @Override
    public TensorBuilder requiresGrad(boolean requiresGrad) {
        this.requiresGrad = requiresGrad;
        return this;
    }

    @Override
    public Tensor build() {
        return DefaultTensorFactory.getInstance().createEmpty(shape, dtype, device, requiresGrad);
    }

    @Override public com.neuroforge.core.api.TensorBuilder fill(float value) { return this; }
}
