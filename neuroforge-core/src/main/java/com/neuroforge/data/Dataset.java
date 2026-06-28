package com.neuroforge.data;
public interface Dataset<T> {
    int size();
    T get(int index);
}
