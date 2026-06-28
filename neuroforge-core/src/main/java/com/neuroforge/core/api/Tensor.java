package com.neuroforge.core.api;

import com.neuroforge.core.DType;
import com.neuroforge.core.Shape;
import com.neuroforge.core.TensorFlags;
import com.neuroforge.core.TensorId;
import com.neuroforge.core.Strides;

public interface Tensor extends AutoCloseable {
    Shape shape();
    DType dtype();
    Device device();
    TensorFlags flags();
    TensorId id();
    TensorStorage storage();

    Tensor add(Tensor other);
    Tensor sub(Tensor other);
    Tensor mul(Tensor other);
    Tensor div(Tensor other);
    Tensor matmul(Tensor other);
    Tensor dot(Tensor other);
    Tensor mv(Tensor other);
    Tensor mm(Tensor other);
    Tensor outer(Tensor other);
    Tensor inner(Tensor other);
    Tensor diag();
    Tensor trace();
    
    Tensor toCpu();
    Tensor toCuda();
    Tensor to(Device targetDevice);
    
    Tensor sum();
    Tensor mean();
    Tensor neg();
    Tensor log();
    
    Tensor relu();
    Tensor gelu();
    Tensor sigmoid();
    Tensor tanh();
    Tensor exp();

    Tensor reshape(long... newShape);
    Tensor flatten();
    Tensor squeeze();
    Tensor squeeze(int dim);
    Tensor unsqueeze(int dim);
    Tensor transpose(int dim0, int dim1);
    Tensor permute(int... dims);
    Tensor slice(int dim, long start, long end, long step);
    Tensor narrow(int dim, long start, long length);
    Tensor select(int dim, long index);
    Tensor expand(long... newShape);
    
    Tensor contiguous();
    boolean isContiguous();
    long storageOffset();
    boolean aliases(Tensor other);
    Strides strides();
    
    boolean requiresGrad();
    Tensor grad();
    void backward();
    Tensor detach();
    void retainGrad();
    void zeroGrad();
    com.neuroforge.core.autograd.GradientNode gradNode();
    
    
    void setRequiresGrad(boolean r);
    void setGradNode(com.neuroforge.core.autograd.GradientNode n);
    void setIsLeaf(boolean l);
    void setGrad(Tensor t);
    
    void close();
}
