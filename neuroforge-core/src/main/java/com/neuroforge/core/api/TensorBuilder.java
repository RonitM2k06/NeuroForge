package com.neuroforge.core.api;

public interface TensorBuilder {
    TensorBuilder requiresGrad(boolean requiresGrad);
    Tensor build();

    TensorBuilder fill(float value);
}
