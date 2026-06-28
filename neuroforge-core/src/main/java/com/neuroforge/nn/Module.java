package com.neuroforge.nn;
import java.util.*;
import java.lang.reflect.Field;
import com.neuroforge.core.api.Tensor;

public abstract class Module {
    protected boolean training = true;
    
    public void train() { setTraining(true); }
    public void eval() { setTraining(false); }
    
    public void setTraining(boolean mode) {
        this.training = mode;
        for (Module m : children()) {
            m.setTraining(mode);
        }
    }
    
    public boolean isTraining() { return training; }
    
    public Map<String, Parameter> namedParameters() {
        Map<String, Parameter> params = new LinkedHashMap<>();
        for (Field f : this.getClass().getDeclaredFields()) {
            f.setAccessible(true);
            try {
                Object val = f.get(this);
                if (val instanceof Parameter) {
                    params.put(f.getName(), (Parameter)val);
                } else if (val instanceof ModuleList) {
                    ModuleList ml = (ModuleList)val;
                    for (int i=0; i<ml.size(); i++) {
                        for (Map.Entry<String, Parameter> entry : ml.get(i).namedParameters().entrySet()) {
                            params.put(f.getName() + "." + i + "." + entry.getKey(), entry.getValue());
                        }
                    }
                } else if (val instanceof Module) {
                    Module m = (Module)val;
                    for (Map.Entry<String, Parameter> entry : m.namedParameters().entrySet()) {
                        params.put(f.getName() + "." + entry.getKey(), entry.getValue());
                    }
                }
            } catch (IllegalAccessException e) {
                throw new RuntimeException(e);
            }
        }
        return params;
    }
    
    public List<Parameter> parameters() {
        return new ArrayList<>(namedParameters().values());
    }
    
    public Map<String, Module> namedChildren() {
        Map<String, Module> children = new LinkedHashMap<>();
        for (Field f : this.getClass().getDeclaredFields()) {
            f.setAccessible(true);
            try {
                Object val = f.get(this);
                if (val instanceof Module) children.put(f.getName(), (Module)val);
            } catch (IllegalAccessException e) {
                throw new RuntimeException(e);
            }
        }
        return children;
    }
    
    public List<Module> children() {
        return new ArrayList<>(namedChildren().values());
    }
    
    public Map<String, Tensor> stateDict() {
        Map<String, Tensor> state = new LinkedHashMap<>();
        for (Map.Entry<String, Parameter> entry : namedParameters().entrySet()) {
            state.put(entry.getKey(), entry.getValue().data());
        }
        return state;
    }
    
    public void loadStateDict(Map<String, Tensor> state) {
        Map<String, Parameter> params = namedParameters();
        for (Map.Entry<String, Tensor> entry : state.entrySet()) {
            if (params.containsKey(entry.getKey())) {
                params.get(entry.getKey()).setData(entry.getValue());
            }
        }
    }
}
