package com.neuroforge.data;
import java.util.*;
public class RandomSampler implements Sampler {
    private final List<Integer> indices;
    public RandomSampler(int size, long seed) {
        indices = new ArrayList<>(size);
        for (int i=0; i<size; i++) indices.add(i);
        Collections.shuffle(indices, new Random(seed));
    }
    @Override public int length() { return indices.size(); }
    @Override public Iterator<Integer> iterator() { return indices.iterator(); }
}
