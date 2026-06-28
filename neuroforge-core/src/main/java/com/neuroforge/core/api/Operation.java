package com.neuroforge.core.api;

import com.neuroforge.core.ir.OperationMetadata;

/**
 * An intermediate representation of mathematical intent.
 * Nodes of this interface form the OperationGraph for eager and lazy execution.
 */
public interface Operation {
    /**
     * @return Immutable metadata defining the operation context.
     */
    OperationMetadata metadata();
    
    /**
     * @return The operation taxonomy name.
     */
    String name();
    
    /**
     * @return The immutable array of tensors acting as inputs.
     */
    Tensor[] inputs();
}
