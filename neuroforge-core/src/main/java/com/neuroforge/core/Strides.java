package com.neuroforge.core;

import java.util.Arrays;

/**
 * Immutable representation of memory step sizes for each dimension.
 */
public final class Strides {
    private final long[] strides;

    private Strides(long... strides) {
        this.strides = (strides == null) ? new long[0] : strides.clone();
    }

    public static Strides of(long... strides) {
        return new Strides(strides);
    }

    /**
     * Computes standard C-contiguous (row-major) strides for a given shape.
     */
    public static Strides contiguous(Shape shape) {
        long[] dims = shape.dimensions();
        long[] s = new long[dims.length];
        long current = 1;
        for (int i = dims.length - 1; i >= 0; i--) {
            s[i] = current;
            current *= dims[i];
        }
        return new Strides(s);
    }
    
    public static Strides scalar() {
        return new Strides();
    }

    public long[] values() {
        return strides.clone();
    }

    public long stride(int index) {
        if (index < 0 || index >= strides.length) {
            throw new IndexOutOfBoundsException("Invalid stride index: " + index);
        }
        return strides[index];
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (o == null || getClass() != o.getClass()) return false;
        Strides other = (Strides) o;
        return Arrays.equals(strides, other.strides);
    }

    @Override
    public int hashCode() {
        return Arrays.hashCode(strides);
    }

    @Override
    public String toString() {
        return "Strides" + Arrays.toString(strides);
    }
}
