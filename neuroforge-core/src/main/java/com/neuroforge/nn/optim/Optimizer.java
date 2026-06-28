package com.neuroforge.nn.optim;
import com.neuroforge.nn.Parameter;
import com.neuroforge.core.api.Tensor;
import java.util.*;

public abstract class Optimizer {
    protected final List<Parameter> params;
    protected float lr;
    
    public Optimizer(List<Parameter> params, float lr) {
        this.params = params;
        this.lr = lr;
    }
    
    public void zeroGrad() {
        for (Parameter p : params) {
            if(p.data().grad() != null) p.data().zeroGrad();
        }
    }
    
    public abstract void step();
    public float getLr() { return lr; }
    public void setLr(float lr) { this.lr = lr; }
}
