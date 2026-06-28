package com.neuroforge.core.semantics;

import com.neuroforge.core.Shape;
import com.neuroforge.core.Strides;

public class BroadcastEngine {
    
    public static Shape broadcastShape(Shape a, Shape b) {
        int maxRank = Math.max(a.rank(), b.rank());
        long[] newDims = new long[maxRank];
        long[] dimsA = a.dimensions();
        long[] dimsB = b.dimensions();
        
        for (int i = 0; i < maxRank; i++) {
            long da = i < (maxRank - a.rank()) ? 1 : dimsA[i - (maxRank - a.rank())];
            long db = i < (maxRank - b.rank()) ? 1 : dimsB[i - (maxRank - b.rank())];
            if (da == db) {
                newDims[i] = da;
            } else if (da == 1) {
                newDims[i] = db;
            } else if (db == 1) {
                newDims[i] = da;
            } else {
                throw new IllegalArgumentException("Cannot broadcast shapes " + a + " and " + b);
            }
        }
        return Shape.of(newDims);
    }
    
    public static boolean areBroadcastable(Shape a, Shape b) {
        try {
            broadcastShape(a, b);
            return true;
        } catch (IllegalArgumentException e) {
            return false;
        }
    }
}
