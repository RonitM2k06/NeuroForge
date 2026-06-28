package com.neuroforge.onnx;

import com.neuroforge.core.api.Device;
import com.neuroforge.nn.modules.Linear;
import com.neuroforge.nn.modules.Sequential;
import org.openjdk.jmh.annotations.*;

import java.io.File;
import java.util.concurrent.TimeUnit;

@State(Scope.Thread)
@BenchmarkMode(Mode.Throughput)
@OutputTimeUnit(TimeUnit.SECONDS)
public class OnnxBenchmark {

    private Sequential model;
    private OnnxExporter exporter;
    private OnnxImporter importer;
    private File tempFile;
    
    static final Device CPU_DEVICE = new Device() {
        @Override public String name() { return "CPU"; }
        @Override public int id() { return 0; }
        @Override public com.neuroforge.core.api.MemoryManager memoryManager() {
            return new com.neuroforge.core.storage.impl.PanamaMemoryManager();
        }
        @Override public void synchronize() {}
    };

    @Setup(Level.Trial)
    public void setup() throws Exception {
        model = new Sequential(
            new Linear(512, 512, true, CPU_DEVICE)
        );
        exporter = new OnnxExporter();
        importer = new OnnxImporter();
        tempFile = File.createTempFile("bench_model", ".onnx");
        tempFile.deleteOnExit();
    }

    @Benchmark
    public void benchmarkExport() {
        exporter.export(model, tempFile);
    }

    @Benchmark
    public OnnxModel benchmarkImport() {
        return importer.importModel(tempFile);
    }
}
