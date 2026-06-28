package com.neuroforge.core;

import java.util.Arrays;

/**
 * Immutable representation of a Tensor's dimensions.
 */
public final class Shape {
    private final long[] dimensions;
    private final long size;

    private Shape(long... dimensions) {
        if (dimensions == null) {
            this.dimensions = new long[0];
        } else {
            this.dimensions = dimensions.clone();
            for (long dim : this.dimensions) {
                if (dim < 0) {
                    throw new IllegalArgumentException("Dimension cannot be negative");
                }
            }
        }
        
        long computedSize = 1;
        if (this.dimensions.length == 0) {
            computedSize = 1; // Scalar
        } else {
            for (long dim : this.dimensions) {
                computedSize *= dim;
            }
        }
        this.size = computedSize;
    }

    public static Shape of(long... dimensions) {
        return new Shape(dimensions);
    }

    public static Shape scalar() {
        return new Shape();
    }

    public long[] dimensions() {
        return dimensions.clone();
    }

    public long dim(int index) {
        if (index < 0 || index >= dimensions.length) {
            throw new IndexOutOfBoundsException("Invalid dimension index: " + index);
        }
        return dimensions[index];
    }

    public int rank() {
        return dimensions.length;
    }

    public long size() {
        return size;
    }

    public boolean isScalar() {
        return dimensions.length == 0;
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (o == null || getClass() != o.getClass()) return false;
        Shape shape = (Shape) o;
        return Arrays.equals(dimensions, shape.dimensions);
    }

    @Override
    public int hashCode() {
        return Arrays.hashCode(dimensions);
    }

    @Override
    public String toString() {
        return "Shape" + Arrays.toString(dimensions);
    }
}
