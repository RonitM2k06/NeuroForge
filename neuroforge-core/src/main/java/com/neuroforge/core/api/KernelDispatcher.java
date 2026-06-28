package com.neuroforge.core.api;

public interface KernelDispatcher {
    Kernel resolve(Operation operation);
}
