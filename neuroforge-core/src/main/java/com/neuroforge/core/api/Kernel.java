package com.neuroforge.core.api;

import com.neuroforge.core.runtime.ExecutionContext;

public interface Kernel {
    String name();
    Tensor execute(ExecutionContext context);
}
