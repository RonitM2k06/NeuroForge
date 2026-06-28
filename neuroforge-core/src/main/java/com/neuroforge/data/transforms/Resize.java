package com.neuroforge.data.transforms;
import com.neuroforge.core.api.Tensor;
public class Resize implements Transform<Tensor, Tensor> {
    private final int height, width;
    public Resize(int height, int width) { this.height = height; this.width = width; }
    @Override public Tensor apply(Tensor input) {
        // mock image resize
        return input;
    }
}
