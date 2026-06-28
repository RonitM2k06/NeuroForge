package com.neuroforge.core.ir;

/**
 * Standard taxonomy of mathematically defined operations.
 */
public enum OperationType {
    // Binary
    ADD, SUBTRACT, MULTIPLY, DIVIDE, MATMUL, GEMM,
    
    // Unary
    NEGATE, EXP, LOG, SQRT, RELU, GELU, SIGMOID, TANH,
    
    // Reduction
    SUM, MEAN, MAX, TRACE,
    
    // Linear Algebra
    DOT, GEMV, EYE,
    
    // Transformation
    RESHAPE, TRANSPOSE, BROADCAST, COPY, FILL
}
