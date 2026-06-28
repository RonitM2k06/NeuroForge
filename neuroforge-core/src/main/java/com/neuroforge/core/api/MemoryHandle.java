package com.neuroforge.core.api;
import java.lang.foreign.MemorySegment;
public interface MemoryHandle {
    MemorySegment segment();
    long size();
    void close();
}
