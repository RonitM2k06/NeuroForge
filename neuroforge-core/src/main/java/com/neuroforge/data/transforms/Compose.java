package com.neuroforge.data.transforms;
import java.util.List;
public class Compose<T> implements Transform<T, T> {
    private final List<Transform<T, T>> transforms;
    public Compose(List<Transform<T, T>> transforms) { this.transforms = transforms; }
    @Override public T apply(T input) {
        T res = input;
        for (Transform<T, T> t : transforms) res = t.apply(res);
        return res;
    }
}
