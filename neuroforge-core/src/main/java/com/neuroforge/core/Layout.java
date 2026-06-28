package com.neuroforge.core;

/**
 * Defines the physical memory mapping topology.
 */
public enum Layout {
    /** Standard dense array indexing based on arithmetic strides. */
    STRIDED,
    
    /** Sparse tensor utilizing coordinate list or compressed sparse row index mapping. */
    SPARSE,
    
    /** Block compressed matrix layout for cache locality optimization. */
    BLOCKED
}
