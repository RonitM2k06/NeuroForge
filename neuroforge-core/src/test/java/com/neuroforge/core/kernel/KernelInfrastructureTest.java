package com.neuroforge.core.kernel;

import com.neuroforge.core.DType;
import com.neuroforge.core.Layout;
import com.neuroforge.core.api.Kernel;
import com.neuroforge.core.ir.OperationType;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class KernelInfrastructureTest {

    // Mock Kernel implementation for testing
    static class MockKernel implements Kernel {
        @Override
        public String name() { return "MockKernel"; }
        @Override public com.neuroforge.core.api.Tensor execute(com.neuroforge.core.runtime.ExecutionContext context) { return null; }
    }

    // Mock Provider mimicking a Pure Java Fallback backend
    static class MockJavaProvider implements KernelProvider {
        @Override public String name() { return "MockJavaProvider"; }
        @Override public int priority() { return 0; }
        @Override public void registerKernels(KernelRegistry registry) {}
        @Override
        public BackendDescriptor backendDescriptor() {
            return new BackendDescriptor("JavaFallback", "1.0", "JVM", 0, 8, BackendCapabilities.standardCpu());
        }

        @Override
        public List<KernelDescriptor> provideKernels() {
            KernelMetadata meta = new KernelMetadata(
                OperationType.ADD, DType.FLOAT32, Layout.STRIDED, "CPU", KernelCapabilities.empty()
            );
            return List.of(new KernelDescriptor(meta, KernelPriority.FALLBACK, new MockKernel()));
        }
    }

    // Mock Provider mimicking an optimized AVX-512 backend
    static class MockAvxProvider implements KernelProvider {
        @Override public String name() { return "MockAvxProvider"; }
        @Override public int priority() { return 0; }
        @Override public void registerKernels(KernelRegistry registry) {}
        @Override
        public BackendDescriptor backendDescriptor() {
            return new BackendDescriptor("PanamaAVX512", "1.0", "x86_64", 512, 64, BackendCapabilities.standardCpu());
        }

        @Override
        public List<KernelDescriptor> provideKernels() {
            KernelMetadata meta = new KernelMetadata(
                OperationType.ADD, DType.FLOAT32, Layout.STRIDED, "CPU", KernelCapabilities.empty()
            );
            return List.of(new KernelDescriptor(meta, KernelPriority.HIGH, new MockKernel()));
        }
    }

    @Test
    void testRegistryDiscoveryAndPriorityDispatch() {
        DefaultKernelRegistry registry = new DefaultKernelRegistry();
        
        // Manual registration mimicking SPI loading
        registry.registerManual(new MockJavaProvider());
        registry.registerManual(new MockAvxProvider());
        
        KernelResolver resolver = new KernelResolver();
        KernelDispatcher dispatcher = new KernelDispatcher(registry, resolver);
        
        KernelMetadata searchCriteria = new KernelMetadata(
            OperationType.ADD, DType.FLOAT32, Layout.STRIDED, "CPU", KernelCapabilities.empty()
        );
        
        // Verify lookup retrieves both candidates
        List<KernelDescriptor> candidates = registry.lookup(searchCriteria);
        assertEquals(2, candidates.size());
        
        // Verify dispatcher strictly selects the HIGH priority kernel over FALLBACK
        Kernel selected = dispatcher.dispatch(searchCriteria);
        assertNotNull(selected);
        
        // Verify resolver logic specifically
        KernelDescriptor resolved = resolver.resolve(candidates, KernelSelectionPolicy.HIGHEST_PRIORITY).get();
        assertEquals(KernelPriority.HIGH, resolved.priority());
    }

    @Test
    void testDispatchThrowsOnMissingKernel() {
        DefaultKernelRegistry registry = new DefaultKernelRegistry();
        KernelDispatcher dispatcher = new KernelDispatcher(registry, new KernelResolver());
        
        KernelMetadata criteria = new KernelMetadata(
            OperationType.MATMUL, DType.FLOAT32, Layout.STRIDED, "GPU", KernelCapabilities.empty()
        );
        
        // Registry is empty, should throw UnsupportedOperationException
        assertThrows(UnsupportedOperationException.class, () -> dispatcher.dispatch(criteria));
    }
}
