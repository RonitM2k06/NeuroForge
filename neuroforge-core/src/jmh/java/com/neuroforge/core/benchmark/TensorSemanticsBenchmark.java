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
@OutputTimeUnit(TimeUnit.NANOSECONDS)
public class TensorSemanticsBenchmark {

    private Tensor t;
    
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
        t = DefaultTensorFactory.getInstance().builder(Shape.of(1000, 1000), DType.FLOAT32, CPU_DEVICE).build();
    }

    @Benchmark
    public Tensor benchmarkTranspose() {
        return t.transpose(0, 1);
    }
    
    @Benchmark
    public Tensor benchmarkSlice() {
        return t.slice(0, 100, 900, 2);
    }
    
    @Benchmark
    public Tensor benchmarkReshape() {
        return t.reshape(1000000);
    }
}
