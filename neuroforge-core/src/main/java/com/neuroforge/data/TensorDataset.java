package com.neuroforge.data;
import com.neuroforge.core.api.Tensor;

public class TensorDataset implements Dataset<Tensor[]> {
    private final Tensor[] tensors;
    private final int length;
    
    public TensorDataset(Tensor... tensors) {
        if (tensors.length == 0) throw new IllegalArgumentException("No tensors");
        this.tensors = tensors;
        this.length = (int)tensors[0].shape().dim(0);
    }
    
    @Override public int size() { return length; }
    
    @Override public Tensor[] get(int index) {
        Tensor[] res = new Tensor[tensors.length];
        for (int i=0; i<tensors.length; i++) {
            res[i] = tensors[i].slice(0, (long)index, (long)(index+1), 1L).squeeze(0);
        }
        return res;
    }
}
