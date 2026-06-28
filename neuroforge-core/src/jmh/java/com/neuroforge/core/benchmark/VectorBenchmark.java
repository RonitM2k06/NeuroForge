package com.neuroforge.core.benchmark;

import com.neuroforge.core.DType;
import com.neuroforge.core.Shape;
import com.neuroforge.core.api.Device;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.impl.DefaultTensorFactory;
import org.openjdk.jmh.annotations.*;

import java.util.concurrent.TimeUnit;
import java.lang.foreign.ValueLayout;

@State(Scope.Thread)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MILLISECONDS)
public class VectorBenchmark {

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
        a = DefaultTensorFactory.getInstance().builder(Shape.of(512, 512), DType.FLOAT32, CPU_DEVICE).build();
        b = DefaultTensorFactory.getInstance().builder(Shape.of(512, 512), DType.FLOAT32, CPU_DEVICE).build();
        
        var aSeg = a.storage().handle().segment();
        var bSeg = b.storage().handle().segment();
        for(long i=0; i<512*512; i++) {
            aSeg.setAtIndex(ValueLayout.JAVA_FLOAT, i, 1.0f);
            bSeg.setAtIndex(ValueLayout.JAVA_FLOAT, i, 2.0f);
        }
    }

    @Benchmark
    public Tensor benchmarkVectorGemm512() {
        return a.matmul(b);
    }
    
    @Benchmark
    public Tensor benchmarkVectorAdd() {
        return a.add(b);
    }
}
