package com.neuroforge.core.backend.cpu;

import com.neuroforge.core.DType;
import com.neuroforge.core.Layout;
import com.neuroforge.core.api.Kernel;
import com.neuroforge.core.backend.cpu.ops.*;
import com.neuroforge.core.ir.OperationType;
import com.neuroforge.core.kernel.*;

import java.util.List;

public class CpuKernelProvider implements KernelProvider {
    @Override
    public BackendDescriptor backendDescriptor() {
        return new BackendDescriptor(
            "CPU_REFERENCE", 
            "1.0", 
            "x86_64", 
            1, 
            8, 
            BackendCapabilities.standardCpu()
        );
    }

    @Override
    public List<KernelDescriptor> provideKernels() {
        return List.of(
            createDesc(OperationType.ADD, new AddKernel()),
            createDesc(OperationType.SUBTRACT, new SubtractKernel()),
            createDesc(OperationType.MULTIPLY, new MultiplyKernel()),
            createDesc(OperationType.DIVIDE, new DivideKernel()),
            createDesc(OperationType.NEGATE, new NegateKernel()),
            createDesc(OperationType.COPY, new CopyKernel()),
            createDesc(OperationType.FILL, new FillKernel()),
            createDesc(OperationType.MATMUL, new GemmKernel()),
            createDesc(OperationType.DOT, new DotKernel()),
            createDesc(OperationType.GEMV, new GemvKernel()),
            createDesc(OperationType.TRACE, new TraceKernel()),
            createDesc(OperationType.EYE, new EyeKernel()),
            createDesc(OperationType.SUM, new SumKernel()),
            createDesc(OperationType.MEAN, new MeanKernel()),
            createDesc(OperationType.LOG, new UnaryKernel("CPU_LOG", Math::log)),
            createDesc(OperationType.RELU, new UnaryKernel("CPU_RELU", x -> Math.max(0, x))),
            createDesc(OperationType.SIGMOID, new UnaryKernel("CPU_SIGMOID", x -> 1.0 / (1.0 + Math.exp(-x)))),
            createDesc(OperationType.TANH, new UnaryKernel("CPU_TANH", Math::tanh)),
            createDesc(OperationType.EXP, new UnaryKernel("CPU_EXP", Math::exp)),
            createDesc(OperationType.GELU, new UnaryKernel("CPU_GELU", x -> 0.5 * x * (1.0 + Math.tanh(Math.sqrt(2.0/Math.PI) * (x + 0.044715 * Math.pow(x, 3))))))
        );
    }

    private KernelDescriptor createDesc(OperationType op, Kernel kernel) {
        KernelMetadata meta = new KernelMetadata(op, null, Layout.STRIDED, "CPU", KernelCapabilities.empty());
        return new KernelDescriptor(meta, KernelPriority.FALLBACK, kernel);
    }

    @Override public String name() { return "CPU"; }
    @Override public int priority() { return 0; }
    @Override public void registerKernels(com.neuroforge.core.kernel.KernelRegistry registry) {}
}
