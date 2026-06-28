package com.neuroforge.core;

/**
 * Immutable record of boolean flags governing Tensor behavior, 
 * primarily around autograd and memory aliasing.
 */
public record TensorFlags(boolean requiresGrad, boolean isView, boolean isLeaf) {

    public TensorFlags withRequiresGrad(boolean requiresGrad) {
        return new TensorFlags(requiresGrad, this.isView, this.isLeaf);
    }
    
    public TensorFlags withIsView(boolean isView) {
        return new TensorFlags(this.requiresGrad, isView, this.isLeaf);
    }
    
    public TensorFlags withIsLeaf(boolean isLeaf) {
        return new TensorFlags(this.requiresGrad, this.isView, isLeaf);
    }

    public static TensorFlags standard() {
        return new TensorFlags(false, false, true);
    }
}
