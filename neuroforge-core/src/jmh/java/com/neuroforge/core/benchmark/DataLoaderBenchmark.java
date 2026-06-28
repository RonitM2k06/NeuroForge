package com.neuroforge.core.benchmark;

import com.neuroforge.core.DType;
import com.neuroforge.core.Shape;
import com.neuroforge.core.api.Device;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.impl.DefaultTensorFactory;
import com.neuroforge.data.*;
import org.openjdk.jmh.annotations.*;

import java.util.concurrent.TimeUnit;

@State(Scope.Thread)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MILLISECONDS)
public class DataLoaderBenchmark {

    private DataLoader<Tensor[]> loader;
    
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
        Tensor x = DefaultTensorFactory.getInstance().builder(Shape.of(1000, 784), DType.FLOAT32, CPU_DEVICE).build();
        TensorDataset dataset = new TensorDataset(x);
        loader = new DataLoader<>(dataset, 32, true, true, 4, CollateFunction::collateTensors);
    }

    @Benchmark
    public void benchmarkDataLoaderIteration() {
        for (Tensor[] batch : loader) {
            // consume batch
        }
    }
}
