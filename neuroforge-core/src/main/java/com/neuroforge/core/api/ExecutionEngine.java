package com.neuroforge.core.api;

public interface ExecutionEngine {
    void dispatch(Operation operation);
    void evaluate(OperationGraph graph);
}
