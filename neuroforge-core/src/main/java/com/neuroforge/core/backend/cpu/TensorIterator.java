package com.neuroforge.core.backend.cpu;

import com.neuroforge.core.api.Tensor;

public class TensorIterator {
    private final long[] shape;
    private final long[] strides;
    private final long[] coords;
    private long offset;
    private final long count;
    private long currentIndex;

    public TensorIterator(Tensor t) {
        this.shape = t.shape().dimensions();
        this.strides = t.strides().values();
        this.coords = new long[shape.length];
        this.offset = t.storageOffset();
        this.count = t.shape().size();
        this.currentIndex = 0;
    }

    public boolean hasNext() {
        return currentIndex < count;
    }

    public long nextOffset() {
        long currentOffset = offset;
        currentIndex++;
        // advance coordinates
        for (int i = shape.length - 1; i >= 0; i--) {
            coords[i]++;
            if (coords[i] < shape[i]) {
                offset += strides[i];
                break;
            } else {
                coords[i] = 0;
                offset -= strides[i] * (shape[i] - 1);
            }
        }
        return currentOffset;
    }
}
