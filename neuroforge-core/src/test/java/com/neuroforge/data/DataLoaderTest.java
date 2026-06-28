package com.neuroforge.data;

import com.neuroforge.core.DType;
import com.neuroforge.core.Shape;
import com.neuroforge.core.api.Device;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.impl.DefaultTensorFactory;
import com.neuroforge.nn.loss.MSELoss;
import com.neuroforge.nn.modules.*;
import com.neuroforge.nn.optim.Adam;
import org.junit.jupiter.api.Test;
import java.lang.foreign.ValueLayout;

import static org.junit.jupiter.api.Assertions.*;

class DataLoaderTest {
    static final Device CPU_DEVICE = new Device() {
        @Override public String name() { return "CPU"; }
        @Override public int id() { return 0; }
        @Override public com.neuroforge.core.api.MemoryManager memoryManager() {
            return new com.neuroforge.core.storage.panama.PanamaMemoryManager(this);
        }
        @Override public void synchronize() {}
    };

    @Test
    void testDataLoaderWithMLP() {
        // Construct a mock MNIST-like dataset (N=100)
        Tensor x = DefaultTensorFactory.getInstance().builder(Shape.of(100, 784), DType.FLOAT32, CPU_DEVICE).build();
        Tensor y = DefaultTensorFactory.getInstance().builder(Shape.of(100, 10), DType.FLOAT32, CPU_DEVICE).build();
        
        // Randomize
        var xs = x.storage().handle().segment();
        var ys = y.storage().handle().segment();
        for(long i=0; i<100*784; i++) xs.setAtIndex(ValueLayout.JAVA_FLOAT, i, (float)Math.random());
        for(long i=0; i<100*10; i++) ys.setAtIndex(ValueLayout.JAVA_FLOAT, i, (float)Math.random());
        
        TensorDataset dataset = new TensorDataset(x, y);
        
        DataLoader<Tensor[]> loader = new DataLoader<>(
            dataset, 
            16, // batch size
            true, // shuffle
            true, // dropLast
            2, // 2 worker threads
            CollateFunction::collateTensors
        );
        
        Sequential model = new Sequential(
            new Linear(784, 128, true, CPU_DEVICE),
            new ReLU(),
            new Linear(128, 10, true, CPU_DEVICE)
        );
        
        Adam optim = new Adam(model.parameters(), 0.01f);
        MSELoss criterion = new MSELoss();
        
        int batchesProcessed = 0;
        
        for (Tensor[] batch : loader) {
            Tensor bx = batch[0];
            Tensor by = batch[1];
            
            // Check batch shape
            assertArrayEquals(new long[]{16, 784}, bx.shape().dimensions());
            assertArrayEquals(new long[]{16, 10}, by.shape().dimensions());
            
            optim.zeroGrad();
            Tensor preds = model.forward(bx);
            Tensor loss = criterion.forward(preds, by);
            loss.backward();
            optim.step();
            
            batchesProcessed++;
        }
        
        // Since dataset size is 100, batchSize=16, dropLast=true, we expect exactly 6 batches.
        assertEquals(6, batchesProcessed);
    }
}
