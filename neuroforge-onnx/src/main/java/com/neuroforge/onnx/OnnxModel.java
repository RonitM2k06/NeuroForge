package com.neuroforge.onnx;
import com.neuroforge.core.graph.OperationGraph;
public class OnnxModel {
    private final OperationGraph graph;
    public OnnxModel(OperationGraph graph) { this.graph = graph; }
    public OperationGraph getGraph() { return graph; }
}
