package com.neuroforge.core.backend.cpu;

import com.neuroforge.core.DType;
import com.neuroforge.core.Shape;
import com.neuroforge.core.api.Kernel;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.impl.DefaultTensorFactory;
import com.neuroforge.core.runtime.ExecutionContext;

public abstract class AbstractCpuKernel implements Kernel {

    @Override
    public Tensor execute(ExecutionContext context) {
        Tensor[] inputs = context.step().node().operation().inputs();
        validate(inputs);
        
        Shape shape = inputs[0].shape();
        for (Tensor t : inputs) {
            if (t != null && !t.shape().isScalar()) {
                shape = t.shape();
                break;
            }
        }
        DType dtype = inputs[0].dtype();
        
        // Allocate Output Tensor
        Tensor output = DefaultTensorFactory.getInstance().builder(shape, dtype, inputs[0].device()).build();
        
        compute(inputs, output);
        return output;
    }

    protected void validate(Tensor[] inputs) {
        if (inputs == null || inputs.length == 0) {
            throw new IllegalArgumentException("No inputs provided to kernel");
        }
        for (int i = 1; i < inputs.length; i++) {
            if (inputs[i] == null) continue;
            if (!java.util.Arrays.equals(inputs[0].shape().dimensions(), inputs[i].shape().dimensions())) {
                if (!inputs[0].shape().isScalar() && !inputs[i].shape().isScalar()) {
                    long[] dims0 = inputs[0].shape().dimensions();
                    long[] dimsI = inputs[i].shape().dimensions();
                    boolean compatible = false;
                    if (dims0.length > dimsI.length) {
                        compatible = true;
                        int offset = dims0.length - dimsI.length;
                        for (int j = 0; j < dimsI.length; j++) {
                            if (dims0[offset + j] != dimsI[j]) { compatible = false; break; }
                        }
                    } else if (dimsI.length > dims0.length) {
                        compatible = true;
                        int offset = dimsI.length - dims0.length;
                        for (int j = 0; j < dims0.length; j++) {
                            if (dimsI[offset + j] != dims0[j]) { compatible = false; break; }
                        }
                    }
                    if (!compatible) {
                        throw new IllegalArgumentException("Shape mismatch: broadcasting not supported except for scalars or suffixes");
                    }
                }
            }
            if (inputs[0].dtype() != inputs[i].dtype()) {
                throw new IllegalArgumentException("DType mismatch. Found: " + inputs[i].dtype() + ", expected: " + inputs[0].dtype());
            }
        }
    }

    protected abstract void compute(Tensor[] inputs, Tensor output);
}
