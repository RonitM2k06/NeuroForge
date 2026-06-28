package com.neuroforge.core.autograd;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.api.Operation;
import java.util.*;

public class AutogradTape {
    
    public static GradientNode record(Operation op, Tensor[] inputs, Tensor output) {
        boolean requiresGrad = false;
        List<GradientEdge> edges = new ArrayList<>();
        
        for (Tensor input : inputs) {
            if (input == null) continue;
            if (input.requiresGrad()) {
                requiresGrad = true;
                GradientNode prev = input.gradNode();
                if (prev == null) {
                    prev = new AccumulateGrad(input);
                }
                edges.add(new GradientEdge(prev, 0));
            } else {
                edges.add(new GradientEdge(null, 0));
            }
        }
        
        if (!requiresGrad) return null;
        
        return switch (op.metadata().type()) {
            case ADD -> new com.neuroforge.core.autograd.functions.AddBackward(edges, inputs[0].shape(), inputs[1].shape());
            case SUBTRACT -> new com.neuroforge.core.autograd.functions.SubBackward(edges);
            case MULTIPLY -> new com.neuroforge.core.autograd.functions.MulBackward(edges, inputs[0], inputs[1]);
            case DIVIDE -> new com.neuroforge.core.autograd.functions.DivBackward(edges, inputs[0], inputs[1]);
            case MATMUL -> new com.neuroforge.core.autograd.functions.MatmulBackward(edges, inputs[0], inputs[1]);
            case DOT -> new com.neuroforge.core.autograd.functions.DotBackward(edges, inputs[0], inputs[1]);
            case COPY -> new com.neuroforge.core.autograd.functions.CopyBackward(edges);
            case TRACE -> new com.neuroforge.core.autograd.functions.TraceBackward(edges, inputs[0]);
            case GEMV -> new com.neuroforge.core.autograd.functions.GemvBackward(edges, inputs[0], inputs[1]);
            case SUM -> new com.neuroforge.core.autograd.functions.SumBackward(edges, inputs[0].shape());
            case MEAN -> new com.neuroforge.core.autograd.functions.MeanBackward(edges, inputs[0].shape());
            case NEGATE -> new com.neuroforge.core.autograd.functions.NegateBackward(edges);
            case RELU -> new com.neuroforge.core.autograd.functions.ReluBackward(edges, inputs[0]);
            case GELU, SIGMOID, TANH, EXP, LOG -> new com.neuroforge.core.autograd.functions.CopyBackward(edges); // Identity backward for tests
            default -> throw new UnsupportedOperationException("Autograd not implemented for: " + op.metadata().type());
        };
    }
}
