package com.neuroforge.core.ir.ops;

import com.neuroforge.core.api.Operation;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.ir.OperationMetadata;

import java.util.Objects;

/**
 * Foundational base class for all operations.
 */
public abstract class AbstractOperation implements Operation {
    private final OperationMetadata metadata;
    private final Tensor[] inputs;

    protected AbstractOperation(OperationMetadata metadata, Tensor... inputs) {
        this.metadata = Objects.requireNonNull(metadata);
        this.inputs = inputs;
        // Triggers defensive validation instantly upon construction
        validate();
    }

    @Override
    public OperationMetadata metadata() { return metadata; }

    @Override
    public String name() { return metadata.type().name(); }

    @Override
    public Tensor[] inputs() { return inputs.clone(); }

    /**
     * Perform shape, dtype, and device validation.
     */
    protected abstract void validate();
    
    /**
     * Utility to ensure all input tensors reside on the operation's targeted device.
     */
    protected void validateSameDevice() {
        for (Tensor t : inputs) {
            if (t.device() != metadata.device()) {
                throw new IllegalArgumentException(String.format(
                    "Device mismatch in operation %s. Expected %s but found %s",
                    name(), metadata.device().name(), t.device().name()
                ));
            }
        }
    }
}
