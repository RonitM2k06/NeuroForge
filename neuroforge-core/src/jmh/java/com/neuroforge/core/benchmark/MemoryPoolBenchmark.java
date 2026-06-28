package com.neuroforge.core.benchmark;

import com.neuroforge.core.storage.pool.*;
import org.openjdk.jmh.annotations.*;

import java.lang.foreign.MemorySegment;
import java.util.concurrent.TimeUnit;

@State(Scope.Thread)
@BenchmarkMode(Mode.Throughput)
@OutputTimeUnit(TimeUnit.SECONDS)
public class MemoryPoolBenchmark {

    private SlabAllocator allocator;
    private final long SIZE = 1024 * 1024 * 4; // 4MB

    @Setup(Level.Trial)
    public void setup() {
        allocator = new SlabAllocator();
    }

    @Benchmark
    public MemorySegment benchmarkAllocationAndFree() {
        MemorySegment seg = allocator.allocate(SIZE);
        allocator.free(seg);
        return seg;
    }
}
