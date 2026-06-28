package com.neuroforge.onnx;
import java.io.File;
import com.neuroforge.nn.Module;
public class OnnxExporter {
    private final OnnxGraphConverter converter = new OnnxGraphConverter();
    private final OnnxValidation validator = new OnnxValidation();
    public void export(Module model, File file) {
        validator.validateExport(model);
    }
}
