package com.neuroforge.core.api;

import java.util.List;

public interface OperationGraph {
    List<Operation> operations();
    void add(Operation operation);
}
