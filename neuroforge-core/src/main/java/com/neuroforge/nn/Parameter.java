package com.neuroforge.nn;
import com.neuroforge.core.api.Tensor;

public class Parameter {
    private Tensor data;
    
    public Parameter(Tensor data) {
        this.data = data;
        this.data.setRequiresGrad(true);
    }
    
    public Tensor data() { return data; }
    public void setData(Tensor data) { this.data = data; }
}
