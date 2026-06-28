package com.neuroforge.core.runtime;

import com.neuroforge.core.DType;
import com.neuroforge.core.Layout;
import com.neuroforge.core.api.Kernel;
import com.neuroforge.core.api.Operation;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.graph.*;
import com.neuroforge.core.ir.OperationId;
import com.neuroforge.core.ir.OperationMetadata;
import com.neuroforge.core.ir.OperationType;
import com.neuroforge.core.kernel.*;
import com.neuroforge.core.plan.DefaultExecutionPlan;
import com.neuroforge.core.plan.ExecutionPlanner;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class ExecutionEngineTest {

    // Mock Device
    static final com.neuroforge.core.api.Device MOCK_DEVICE = new com.neuroforge.core.api.Device() {
        @Override public String name() { return "CPU"; }
        @Override public int id() { return 0; }
        @Override public com.neuroforge.core.api.MemoryManager memoryManager() { return null; }
        @Override public void synchronize() {}
    };

    // Mock Operation
    static class MockOp implements Operation {
        private final OperationMetadata meta;
        MockOp(OperationType type) {
            this.meta = new OperationMetadata(OperationId.generate(), type, DType.FLOAT32, MOCK_DEVICE, type.name());
        }
        @Override public OperationMetadata metadata() { return meta; }
        @Override public String name() { return meta.type().name(); }
        @Override public Tensor[] inputs() { return new Tensor[0]; }
    }

    // Mock Kernel
    static class MockKernel implements Kernel {
        @Override public String name() { return "MockKernel"; }
        @Override public com.neuroforge.core.api.Tensor execute(com.neuroforge.core.runtime.ExecutionContext context) { return null; }
    }

    // Mock Kernel Provider
    static class MockProvider implements KernelProvider {
        @Override public String name() { return "MockProvider"; }
        @Override public int priority() { return 0; }
        @Override public void registerKernels(KernelRegistry registry) {}
        @Override public BackendDescriptor backendDescriptor() { return null; }
        @Override public List<KernelDescriptor> provideKernels() {
            KernelMetadata addMeta = new KernelMetadata(OperationType.ADD, DType.FLOAT32, Layout.STRIDED, "CPU", KernelCapabilities.empty());
            return List.of(new KernelDescriptor(addMeta, KernelPriority.FALLBACK, new MockKernel()));
        }
    }

    @Test
    void testSuccessfulExecutionLifecycle() {
        DefaultKernelRegistry registry = new DefaultKernelRegistry();
        registry.registerManual(new MockProvider()); // Provides ADD kernel
        
        KernelDispatcher dispatcher = new KernelDispatcher(registry, new KernelResolver());
        DefaultExecutionEngine engine = new DefaultExecutionEngine(dispatcher);

        // Build Graph with single ADD operation
        GraphBuilder builder = new GraphBuilder("Test");
        builder.addNode(new MockOp(OperationType.ADD));
        ExecutionPlan plan = ExecutionPlanner.plan(builder.build());

        ExecutionResult result = engine.execute(plan);

        assertEquals(ExecutionState.COMPLETED, result.state());
        assertEquals(1, engine.getStatistics().successfulOperations.get());
        assertEquals(1, engine.getStatistics().dispatcherInvocations.get());
        assertEquals(0, engine.getStatistics().failedOperations.get());
    }

    @Test
    void testExecutionFailsWhenKernelMissing() {
        DefaultKernelRegistry registry = new DefaultKernelRegistry(); // Empty registry
        KernelDispatcher dispatcher = new KernelDispatcher(registry, new KernelResolver());
        DefaultExecutionEngine engine = new DefaultExecutionEngine(dispatcher);

        // Build Graph with single SUBTRACT operation (missing kernel)
        GraphBuilder builder = new GraphBuilder("Test");
        builder.addNode(new MockOp(OperationType.SUBTRACT));
        ExecutionPlan plan = ExecutionPlanner.plan(builder.build());

        ExecutionResult result = engine.execute(plan);

        assertEquals(ExecutionState.FAILED, result.state());
        assertTrue(result.error() instanceof ExecutionException);
        assertEquals(1, engine.getStatistics().failedOperations.get());
        assertEquals(0, engine.getStatistics().successfulOperations.get());
    }
}
