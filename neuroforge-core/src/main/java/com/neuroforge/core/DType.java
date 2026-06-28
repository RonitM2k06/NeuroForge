package com.neuroforge.core;
import java.lang.foreign.ValueLayout;
public enum DType {
    FLOAT32(4, ValueLayout.JAVA_FLOAT),
    FLOAT64(8, ValueLayout.JAVA_DOUBLE),
    INT32(4, ValueLayout.JAVA_INT),
    INT64(8, ValueLayout.JAVA_LONG),
    BOOLEAN(1, ValueLayout.JAVA_BYTE);
    private final int bytes;
    private final ValueLayout layout;
    DType(int bytes, ValueLayout layout) {
        this.bytes = bytes;
        this.layout = layout;
    }
    public int bytes() {
        return bytes;
    }
    public ValueLayout layout() {
        return layout;
    }
}

