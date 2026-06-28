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
public class LinearAlgebraBenchmark {

    private Tensor a;
    private Tensor b;
    private Tensor vec;
    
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
        // A: 256x256, B: 256x256
        a = DefaultTensorFactory.getInstance().builder(Shape.of(256, 256), DType.FLOAT32, CPU_DEVICE).build();
        b = DefaultTensorFactory.getInstance().builder(Shape.of(256, 256), DType.FLOAT32, CPU_DEVICE).build();
        vec = DefaultTensorFactory.getInstance().builder(Shape.of(256), DType.FLOAT32, CPU_DEVICE).build();
        
        var segA = a.storage().handle().segment();
        var segB = b.storage().handle().segment();
        for(long i=0; i<256*256; i++) {
            segA.setAtIndex(ValueLayout.JAVA_FLOAT, i, 1.0f);
            segB.setAtIndex(ValueLayout.JAVA_FLOAT, i, 2.0f);
        }
    }

    @Benchmark
    public Tensor benchmarkGemm() {
        return a.matmul(b);
    }
    
    @Benchmark
    public Tensor benchmarkGemv() {
        return a.mv(vec);
    }
}
