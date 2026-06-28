package com.neuroforge.data;
import java.util.*;
public class CsvDataset implements Dataset<String[]> {
    private final List<String[]> rows = new ArrayList<>();
    public CsvDataset(String path) {
        // mock for phase 14
        rows.add(new String[]{"0.0", "1.0"});
    }
    @Override public int size() { return rows.size(); }
    @Override public String[] get(int index) { return rows.get(index); }
}
