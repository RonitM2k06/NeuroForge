package com.neuroforge.core.backend.cuda;
public class CudaStream {
    private static final CudaStream DEFAULT = new CudaStream();
    public static CudaStream getDefault() { return DEFAULT; }
    public void synchronize() { }
}
