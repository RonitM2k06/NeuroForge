package com.neuroforge.core.storage.pool;
import com.neuroforge.core.api.Tensor;
public class TensorRecycler {
    private static final SlabAllocator allocator = new SlabAllocator();
    public static void recycle(Tensor t) {
        allocator.free(t.storage().handle().segment());
    }
    public static SlabAllocator getAllocator() { return allocator; }
}
