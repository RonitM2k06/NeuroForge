package com.neuroforge.core.kernel;

/**
 * Strategy definitions for resolving overlapping kernel implementations.
 */
public enum KernelSelectionPolicy {
    /** Strict precedence-based resolution (e.g. HIGH beats FALLBACK). */
    HIGHEST_PRIORITY, 
    
    /** Resolves to the first valid kernel discovered (fastest lookup). */
    FIRST_MATCH
}
