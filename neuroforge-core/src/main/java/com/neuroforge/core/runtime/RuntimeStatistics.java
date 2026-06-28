package com.neuroforge.core.runtime;

import java.util.concurrent.atomic.AtomicLong;

/**
 * Diagnostic metrics accumulated during graph execution.
 */
public class RuntimeStatistics {
    public final AtomicLong executionTimeMs = new AtomicLong(0);
    public final AtomicLong operationCount = new AtomicLong(0);
    public final AtomicLong successfulOperations = new AtomicLong(0);
    public final AtomicLong failedOperations = new AtomicLong(0);
    public final AtomicLong dispatcherInvocations = new AtomicLong(0);
    public final AtomicLong peakTemporaryTensors = new AtomicLong(0);
}
