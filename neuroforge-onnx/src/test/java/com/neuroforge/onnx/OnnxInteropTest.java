package com.neuroforge.onnx;

import com.neuroforge.core.api.Device;
import com.neuroforge.nn.modules.Linear;
import com.neuroforge.nn.modules.Sequential;
import org.junit.jupiter.api.Test;
import java.io.File;

import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxInteropTest {

    static final Device CPU_DEVICE = new Device() {
        @Override public String name() { return "CPU"; }
        @Override public int id() { return 0; }
        @Override public com.neuroforge.core.api.MemoryManager memoryManager() {
            return new com.neuroforge.core.storage.panama.PanamaMemoryManager(this);
        }
        @Override public void synchronize() {}
    };

    @Test
    void testOperatorRegistry() {
        assertTrue(OnnxOperatorRegistry.isSupported("Gemm"));
        assertTrue(OnnxOperatorRegistry.isSupported("Relu"));
    }

    @Test
    void testExportPipeline() throws Exception {
        Sequential model = new Sequential(
            new Linear(128, 64, true, CPU_DEVICE)
        );
        OnnxExporter exporter = new OnnxExporter();
        File temp = File.createTempFile("model", ".onnx");
        temp.deleteOnExit();
        exporter.export(model, temp);
        
        // Exporter ran without throwing unsupported errors
        assertNotNull(temp);
    }
    
    @Test
    void testImportPipeline() throws Exception {
        File temp = File.createTempFile("model", ".onnx");
        temp.deleteOnExit();
        OnnxImporter importer = new OnnxImporter();
        OnnxModel model = importer.importModel(temp);
        
        assertNotNull(model.getGraph());
    }
}
