package com.neuroforge.nn;

import com.neuroforge.core.DType;
import com.neuroforge.core.Shape;
import com.neuroforge.core.api.Device;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.impl.DefaultTensorFactory;
import com.neuroforge.nn.modules.*;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class ModuleTest {
    static final Device CPU_DEVICE = new Device() {
        @Override public String name() { return "CPU"; }
        @Override public int id() { return 0; }
        @Override public com.neuroforge.core.api.MemoryManager memoryManager() {
            return new com.neuroforge.core.storage.panama.PanamaMemoryManager(this);
        }
        @Override public void synchronize() {}
    };
    
    public static class MLP extends Module {
        public Sequential layers;
        
        public MLP() {
            layers = new Sequential(
                new Linear(128, 64, true, CPU_DEVICE),
                new ReLU(),
                new Linear(64, 10, true, CPU_DEVICE),
                new Softmax()
            );
        }
        
        public Tensor forward(Tensor x) {
            return layers.forward(x);
        }
    }
    
    // Mock Softmax for test since we didn't implement real softmax kernel, we use Identity fallback
    public static class Softmax extends Module {
        public Tensor forward(Tensor x) { return x; }
    }

    @Test
    void testParameterDiscovery() {
        MLP mlp = new MLP();
        var params = mlp.namedParameters();
        
        assertTrue(params.containsKey("layers.modules.0.weight") || params.containsKey("layers.0.weight") || params.containsKey("layers.layers.0.weight"));
        assertTrue(params.containsKey("layers.modules.0.bias") || params.containsKey("layers.0.bias") || params.containsKey("layers.layers.0.bias"));
        assertTrue(params.containsKey("layers.modules.2.weight") || params.containsKey("layers.2.weight") || params.containsKey("layers.layers.2.weight"));
        assertTrue(params.containsKey("layers.modules.2.bias") || params.containsKey("layers.2.bias") || params.containsKey("layers.layers.2.bias"));
        
        assertEquals(4, params.size());
    }
    
    @Test
    void testForwardPass() {
        MLP mlp = new MLP();
        Tensor input = DefaultTensorFactory.getInstance().builder(Shape.of(32, 128), DType.FLOAT32, CPU_DEVICE).build();
        
        Tensor output = mlp.forward(input);
        
        assertNotNull(output);
        assertArrayEquals(new long[]{32, 10}, output.shape().dimensions());
    }
    
    @Test
    void testTrainEvalMode() {
        MLP mlp = new MLP();
        assertTrue(mlp.isTraining());
        
        mlp.eval();
        assertFalse(mlp.isTraining());
        assertFalse(((ModuleList)mlp.layers.children().get(0)).get(0).isTraining()); // Linear should be eval
    }
}
