package com.neuroforge.data;
import java.util.Iterator;
public class SequentialSampler implements Sampler {
    private final int size;
    public SequentialSampler(int size) { this.size = size; }
    @Override public int length() { return size; }
    @Override public Iterator<Integer> iterator() {
        return new Iterator<>() {
            int current = 0;
            @Override public boolean hasNext() { return current < size; }
            @Override public Integer next() { return current++; }
        };
    }
}
