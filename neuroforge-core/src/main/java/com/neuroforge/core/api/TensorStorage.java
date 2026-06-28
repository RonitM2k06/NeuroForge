package com.neuroforge.core.api;

public interface TensorStorage {
    Allocation allocation();
    void acquire();
    void release();
    boolean isReleased();
    MemoryHandle handle();
}
