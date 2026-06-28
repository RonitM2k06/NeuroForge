package com.neuroforge.core.benchmark;

import com.neuroforge.core.DType;
import com.neuroforge.core.Shape;
import com.neuroforge.core.api.Device;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.impl.DefaultTensorFactory;
import com.neuroforge.nn.modules.*;
import com.neuroforge.nn.Sequential;
import org.openjdk.jmh.annotations.*;

import java.util.concurrent.TimeUnit;

@State(Scope.Thread)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MILLISECONDS)
public class ModuleBenchmark {

    private Sequential mlp;
    private Tensor input;
    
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
        mlp = new Sequential(
            new Linear(768, 3072, true, CPU_DEVICE),
            new GELU(),
            new Linear(3072, 768, true, CPU_DEVICE)
        );
        input = DefaultTensorFactory.getInstance().builder(Shape.of(32, 768), DType.FLOAT32, CPU_DEVICE).build();
    }

    @Benchmark
    public Tensor benchmarkMLPForward() {
        return mlp.forward(input);
    }
}
