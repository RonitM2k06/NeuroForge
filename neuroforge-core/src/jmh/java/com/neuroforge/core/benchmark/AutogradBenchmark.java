package com.neuroforge.core.benchmark;

import com.neuroforge.core.DType;
import com.neuroforge.core.Shape;
import com.neuroforge.core.api.Device;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.impl.DefaultTensorFactory;
import org.openjdk.jmh.annotations.*;

import java.util.concurrent.TimeUnit;

@State(Scope.Thread)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MICROSECONDS)
public class AutogradBenchmark {

    private Tensor a, b;
    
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
        a = DefaultTensorFactory.getInstance().builder(Shape.of(64, 64), DType.FLOAT32, CPU_DEVICE).build();
        b = DefaultTensorFactory.getInstance().builder(Shape.of(64, 64), DType.FLOAT32, CPU_DEVICE).build();
        a.setRequiresGrad(true);
        b.setRequiresGrad(true);
    }

    @Benchmark
    public Tensor benchmarkForwardTapeOverhead() {
        return a.matmul(b);
    }
    
    @Benchmark
    public void benchmarkBackward() {
        Tensor loss = a.matmul(b).trace();
        loss.backward();
    }
}
