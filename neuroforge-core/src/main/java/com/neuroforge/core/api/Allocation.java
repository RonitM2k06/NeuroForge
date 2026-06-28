package com.neuroforge.core.api;

public interface Allocation {
    MemoryHandle handle();
    long offset();
    long size();
}
