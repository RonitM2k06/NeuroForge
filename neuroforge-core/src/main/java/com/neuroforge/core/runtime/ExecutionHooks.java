package com.neuroforge.core.runtime;

import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;

/**
 * Thread-safe registry for ExecutionListeners.
 */
public class ExecutionHooks {
    private final List<ExecutionListener> listeners = new CopyOnWriteArrayList<>();

    public void addListener(ExecutionListener listener) {
        listeners.add(listener);
    }

    public List<ExecutionListener> getListeners() {
        return listeners;
    }
}
