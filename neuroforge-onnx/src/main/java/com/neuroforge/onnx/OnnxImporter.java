package com.neuroforge.onnx;
import java.io.File;
import com.neuroforge.core.graph.OperationGraph;
public class OnnxImporter {
    private final OnnxParser parser = new OnnxParser();
    private final OnnxValidation validator = new OnnxValidation();
    public OnnxModel importModel(File file) {
        OperationGraph graph = parser.parse(file);
        validator.validateImport(graph);
        return new OnnxModel(graph);
    }
}
