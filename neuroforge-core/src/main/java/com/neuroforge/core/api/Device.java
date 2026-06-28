package com.neuroforge.core.api;

public interface Device {
    String name();
    int id();
    MemoryManager memoryManager();
    void synchronize();
}
