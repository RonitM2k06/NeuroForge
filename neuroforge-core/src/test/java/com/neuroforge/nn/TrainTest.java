package com.neuroforge.nn;

import com.neuroforge.core.DType;
import com.neuroforge.core.Shape;
import com.neuroforge.core.api.Device;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.impl.DefaultTensorFactory;
import com.neuroforge.nn.loss.MSELoss;
import com.neuroforge.nn.modules.Linear;
import com.neuroforge.nn.modules.ReLU;
import com.neuroforge.nn.modules.Sequential;
import com.neuroforge.nn.optim.SGD;
import org.junit.jupiter.api.Test;

import java.lang.foreign.ValueLayout;

import static org.junit.jupiter.api.Assertions.assertTrue;

class TrainTest {
    static final Device CPU_DEVICE = new Device() {
        @Override public String name() { return "CPU"; }
        @Override public int id() { return 0; }
        @Override public com.neuroforge.core.api.MemoryManager memoryManager() {
            return new com.neuroforge.core.storage.panama.PanamaMemoryManager(this);
        }
        @Override public void synchronize() {}
    };

    @Test
    void testXORConvergence() {
        Sequential model = new Sequential(
            new Linear(2, 8, true, CPU_DEVICE),
            new ReLU(),
            new Linear(8, 1, true, CPU_DEVICE)
        );
        
        SGD optim = new SGD(model.parameters(), 0.05f);
        MSELoss criterion = new MSELoss();
        
        Tensor x = DefaultTensorFactory.getInstance().builder(Shape.of(4, 2), DType.FLOAT32, CPU_DEVICE).build();
        Tensor y = DefaultTensorFactory.getInstance().builder(Shape.of(4, 1), DType.FLOAT32, CPU_DEVICE).build();
        
        // XOR inputs
        var xs = x.storage().handle().segment();
        xs.setAtIndex(ValueLayout.JAVA_FLOAT, 0, 0f); xs.setAtIndex(ValueLayout.JAVA_FLOAT, 1, 0f);
        xs.setAtIndex(ValueLayout.JAVA_FLOAT, 2, 0f); xs.setAtIndex(ValueLayout.JAVA_FLOAT, 3, 1f);
        xs.setAtIndex(ValueLayout.JAVA_FLOAT, 4, 1f); xs.setAtIndex(ValueLayout.JAVA_FLOAT, 5, 0f);
        xs.setAtIndex(ValueLayout.JAVA_FLOAT, 6, 1f); xs.setAtIndex(ValueLayout.JAVA_FLOAT, 7, 1f);
        
        var ys = y.storage().handle().segment();
        ys.setAtIndex(ValueLayout.JAVA_FLOAT, 0, 0f);
        ys.setAtIndex(ValueLayout.JAVA_FLOAT, 1, 1f);
        ys.setAtIndex(ValueLayout.JAVA_FLOAT, 2, 1f);
        ys.setAtIndex(ValueLayout.JAVA_FLOAT, 3, 0f);
        
        float initialLoss = 0f;
        float finalLoss = 0f;
        
        for (int epoch = 0; epoch < 5000; epoch++) {
            Tensor preds = model.forward(x);
            Tensor loss = criterion.forward(preds, y);
            
            float lossVal = loss.storage().handle().segment().getAtIndex(ValueLayout.JAVA_FLOAT, 0);
            
            if (epoch == 0) initialLoss = lossVal;
            if (epoch == 4999) finalLoss = lossVal;
            
            optim.zeroGrad();
            loss.backward();
            optim.step();
            
            if (lossVal < 0.05f) {
                finalLoss = lossVal;
                break;
            }
        }
        
        assertTrue(finalLoss < initialLoss, "Loss should decrease");
        assertTrue(finalLoss < 0.1f, "Model should converge on XOR");
    }
}
