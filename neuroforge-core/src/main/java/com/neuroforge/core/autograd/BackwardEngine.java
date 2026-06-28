package com.neuroforge.core.autograd;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.impl.DefaultTensorFactory;
import com.neuroforge.core.DType;
import java.util.*;
import java.lang.foreign.ValueLayout;

@SuppressWarnings("preview")
public class BackwardEngine {
    public static void backward(Tensor root) {
        if (!root.requiresGrad()) throw new IllegalStateException("Tensor does not require grad");
        
        List<GradientNode> topo = new ArrayList<>();
        Set<GradientNode> visited = new HashSet<>();
        Map<GradientNode, Integer> inDegree = new HashMap<>();
        
        buildTopo(root.gradNode(), visited, topo, inDegree);
        Collections.reverse(topo); // Root first
        
        Map<GradientNode, Tensor[]> nodeGrads = new HashMap<>();
        
        // Seed gradient (1.0)
        Tensor rootGrad = DefaultTensorFactory.getInstance().builder(root.shape(), root.dtype(), root.device()).build();
        long size = root.shape().size();
        var seg = rootGrad.storage().handle().segment();
        if (root.dtype() == DType.FLOAT32) {
            for (long i = 0; i < size; i++) seg.setAtIndex(ValueLayout.JAVA_FLOAT, i, 1.0f);
        } else if (root.dtype() == DType.FLOAT64) {
            for (long i = 0; i < size; i++) seg.setAtIndex(ValueLayout.JAVA_DOUBLE, i, 1.0);
        }
        
        nodeGrads.put(root.gradNode(), new Tensor[]{ rootGrad });
        
        for (GradientNode node : topo) {
            Tensor[] grads = nodeGrads.getOrDefault(node, new Tensor[0]);
            if (grads.length == 0 || grads[0] == null) continue;
            
            Tensor[] nextGrads = node.apply(grads);
            
            List<GradientEdge> edges = node.nextEdges();
            for (int i = 0; i < edges.size(); i++) {
                GradientEdge edge = edges.get(i);
                if (edge.node() != null && nextGrads != null && nextGrads.length > i && nextGrads[i] != null) {
                    Tensor[] targetGrads = nodeGrads.get(edge.node());
                    if (targetGrads == null) {
                        targetGrads = new Tensor[Math.max(4, edge.inputIndex() + 1)];
                        nodeGrads.put(edge.node(), targetGrads);
                    } else if (targetGrads.length <= edge.inputIndex()) {
                        targetGrads = java.util.Arrays.copyOf(targetGrads, Math.max(targetGrads.length * 2, edge.inputIndex() + 1));
                        nodeGrads.put(edge.node(), targetGrads);
                    }
                    if (targetGrads[edge.inputIndex()] == null) {
                        targetGrads[edge.inputIndex()] = nextGrads[i];
                    } else {
                        targetGrads[edge.inputIndex()] = targetGrads[edge.inputIndex()].add(nextGrads[i]);
                    }
                }
            }
        }
    }
    
    private static void buildTopo(GradientNode node, Set<GradientNode> visited, List<GradientNode> topo, Map<GradientNode, Integer> inDegree) {
        if (node == null || visited.contains(node)) return;
        visited.add(node);
        for (GradientEdge edge : node.nextEdges()) {
            if (edge.node() != null) {
                inDegree.put(edge.node(), inDegree.getOrDefault(edge.node(), 0) + 1);
                buildTopo(edge.node(), visited, topo, inDegree);
            }
        }
        topo.add(node);
    }
}
