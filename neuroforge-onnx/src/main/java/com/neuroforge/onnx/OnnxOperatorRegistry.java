package com.neuroforge.onnx;
import java.util.HashSet;
import java.util.Set;
public class OnnxOperatorRegistry {
    private static final Set<String> SUPPORTED = new HashSet<>();
    static {
        SUPPORTED.add("Add"); SUPPORTED.add("Sub"); SUPPORTED.add("Mul"); SUPPORTED.add("Div");
        SUPPORTED.add("MatMul"); SUPPORTED.add("Gemm"); SUPPORTED.add("Relu");
        SUPPORTED.add("Sigmoid"); SUPPORTED.add("Tanh"); SUPPORTED.add("Gelu");
        SUPPORTED.add("Softmax"); SUPPORTED.add("Reshape"); SUPPORTED.add("Flatten");
        SUPPORTED.add("Transpose"); SUPPORTED.add("Slice"); SUPPORTED.add("Concat");
        SUPPORTED.add("ReduceMean"); SUPPORTED.add("ReduceSum");
    }
    public static boolean isSupported(String opType) { return SUPPORTED.contains(opType); }
}
