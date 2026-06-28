package com.neuroforge.core.api;

public interface MemoryManager {
    Device device();
    Allocation allocate(long bytes);
    void free(Allocation allocation);
    MemoryHandle allocate(long elements, com.neuroforge.core.DType dtype);
    void free(MemoryHandle handle);
}
