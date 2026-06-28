package com.neuroforge.core.api;

import com.neuroforge.core.DType;

public interface KernelRegistry {
    void register(String operationName, Device device, DType dtype, Kernel kernel);
    Kernel lookup(String operationName, Device device, DType dtype);
}
