package com.neuroforge.core.benchmark;

import com.neuroforge.core.DType;
import com.neuroforge.core.Shape;
import com.neuroforge.core.api.Device;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.impl.DefaultTensorFactory;
import org.openjdk.jmh.annotations.*;

import java.lang.foreign.ValueLayout;
import java.util.concurrent.TimeUnit;

@State(Scope.Thread)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MILLISECONDS)
public class CpuExecutionBenchmark {

    private Tensor a;
    private Tensor b;
    
    static final Device CPU_DEVICE = new Device() {
        @Override public String name() { return "CPU"; }
        @Override public int id() { return 0; }
        @Override public com.neuroforge.core.api.MemoryManager memoryManager() {
            return new com.neuroforge.core.storage.impl.PanamaMemoryManager();
        }
        @Override public void synchronize() {}
    };

    @Setup(Level.Trial)
    public void setup() {
        Shape shape = new Shape(1000, 1000); // 1 Million elements
        a = DefaultTensorFactory.getInstance().builder(shape, DType.FLOAT32, CPU_DEVICE).build();
        b = DefaultTensorFactory.getInstance().builder(shape, DType.FLOAT32, CPU_DEVICE).build();
        
        var segA = a.storage().handle().segment();
        var segB = b.storage().handle().segment();
        for(long i=0; i<1000000; i++) {
            segA.setAtIndex(ValueLayout.JAVA_FLOAT, i, 1.0f);
            segB.setAtIndex(ValueLayout.JAVA_FLOAT, i, 2.0f);
        }
    }

    @Benchmark
    public void benchmarkAdd() {
        Tensor result = a.add(b);
    }
}
