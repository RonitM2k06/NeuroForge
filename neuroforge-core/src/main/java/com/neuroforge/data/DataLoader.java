package com.neuroforge.data;
import com.neuroforge.core.api.Tensor;
import java.util.*;
import java.util.concurrent.*;
import java.util.function.Function;

public class DataLoader<T> implements Iterable<Tensor[]> {
    private final Dataset<T> dataset;
    private final int batchSize;
    private final boolean dropLast;
    private final Sampler sampler;
    private final int numWorkers;
    private final Function<List<T>, Tensor[]> collateFn;
    
    public DataLoader(Dataset<T> dataset, int batchSize, boolean shuffle, boolean dropLast, int numWorkers, Function<List<T>, Tensor[]> collateFn) {
        this.dataset = dataset;
        this.batchSize = batchSize;
        this.dropLast = dropLast;
        this.sampler = shuffle ? new RandomSampler(dataset.size(), 42) : new SequentialSampler(dataset.size());
        this.numWorkers = numWorkers;
        this.collateFn = collateFn;
    }
    
    @Override public Iterator<Tensor[]> iterator() {
        return new DataLoaderIterator();
    }
    
    private class DataLoaderIterator implements Iterator<Tensor[]> {
        private final Iterator<Integer> samplerIter = sampler.iterator();
        private final ExecutorService executor = numWorkers > 0 ? Executors.newFixedThreadPool(numWorkers) : null;
        private Future<Tensor[]> prefetch = null;
        
        public DataLoaderIterator() {
            if (executor != null) prefetch = submitNextBatch();
        }
        
        private Future<Tensor[]> submitNextBatch() {
            List<Integer> batchIndices = new ArrayList<>();
            while (samplerIter.hasNext() && batchIndices.size() < batchSize) {
                batchIndices.add(samplerIter.next());
            }
            if (batchIndices.isEmpty() || (dropLast && batchIndices.size() < batchSize)) {
                return null;
            }
            
            return executor.submit(() -> {
                List<T> batch = new ArrayList<>();
                for (int idx : batchIndices) batch.add(dataset.get(idx));
                return collateFn.apply(batch);
            });
        }
        
        @Override public boolean hasNext() {
            if (executor != null) {
                return prefetch != null;
            } else {
                return samplerIter.hasNext(); // simplified sync check
            }
        }
        
        @Override public Tensor[] next() {
            if (executor != null) {
                try {
                    Tensor[] res = prefetch.get();
                    prefetch = submitNextBatch();
                    if (prefetch == null) {
                        executor.shutdown(); // cleanly shutdown pool when depleted
                    }
                    return res;
                } catch (Exception e) {
                    throw new RuntimeException(e);
                }
            } else {
                List<Integer> batchIndices = new ArrayList<>();
                while (samplerIter.hasNext() && batchIndices.size() < batchSize) {
                    batchIndices.add(samplerIter.next());
                }
                List<T> batch = new ArrayList<>();
                for (int idx : batchIndices) batch.add(dataset.get(idx));
                return collateFn.apply(batch);
            }
        }
    }
}
