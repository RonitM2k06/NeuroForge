package com.neuroforge.core.runtime;

/**
 * Lightweight micro-benchmarking tool for tracking execution latencies.
 */
public class RuntimeProfiler {
    public long start() {
        return System.nanoTime();
    }
    
    public long stop(long startTimeNs) {
        return System.nanoTime() - startTimeNs;
    }
}
