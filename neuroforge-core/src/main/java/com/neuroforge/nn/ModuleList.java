package com.neuroforge.nn;
import java.util.*;

public class ModuleList extends Module {
    private final List<Module> modules = new ArrayList<>();
    
    public ModuleList(Module... mods) {
        modules.addAll(Arrays.asList(mods));
    }
    
    public void append(Module m) { modules.add(m); }
    public Module get(int index) { return modules.get(index); }
    public int size() { return modules.size(); }
    
    @Override
    public List<Module> children() {
        return new ArrayList<>(modules);
    }
}
