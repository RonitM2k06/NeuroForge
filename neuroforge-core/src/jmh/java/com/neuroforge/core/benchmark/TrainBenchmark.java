package com.neuroforge.core.benchmark;

import com.neuroforge.core.DType;
import com.neuroforge.core.Shape;
import com.neuroforge.core.api.Device;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.impl.DefaultTensorFactory;
import com.neuroforge.nn.loss.MSELoss;
import com.neuroforge.nn.modules.*;
import com.neuroforge.nn.optim.SGD;
import org.openjdk.jmh.annotations.*;

import java.util.concurrent.TimeUnit;

@State(Scope.Thread)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MILLISECONDS)
public class TrainBenchmark {

    private Sequential mlp;
    private Tensor input;
    private Tensor target;
    private SGD optim;
    private MSELoss lossFn;
    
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
            new Linear(128, 64, true, CPU_DEVICE),
            new ReLU(),
            new Linear(64, 10, true, CPU_DEVICE)
        );
        input = DefaultTensorFactory.getInstance().builder(Shape.of(32, 128), DType.FLOAT32, CPU_DEVICE).build();
        target = DefaultTensorFactory.getInstance().builder(Shape.of(32, 10), DType.FLOAT32, CPU_DEVICE).build();
        optim = new SGD(mlp.parameters(), 0.01f);
        lossFn = new MSELoss();
    }

    @Benchmark
    public void benchmarkTrainingStep() {
        optim.zeroGrad();
        Tensor preds = mlp.forward(input);
        Tensor loss = lossFn.forward(preds, target);
        loss.backward();
        optim.step();
    }
}
