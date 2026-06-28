package com.neuroforge.core.semantics;

import com.neuroforge.core.Shape;
import com.neuroforge.core.Strides;

public class ViewEngine {
    
    public static boolean isContiguous(Shape shape, Strides strides) {
        Strides expected = Strides.contiguous(shape);
        return expected.equals(strides);
    }

    public static ViewResult reshape(Shape shape, Strides strides, long offset, long[] newShapeArr) {
        long size = shape.size();
        long newSize = 1;
        int inferIndex = -1;
        
        for (int i = 0; i < newShapeArr.length; i++) {
            if (newShapeArr[i] == -1) {
                if (inferIndex != -1) throw new IllegalArgumentException("Only one dimension can be inferred (-1)");
                inferIndex = i;
            } else {
                newSize *= newShapeArr[i];
            }
        }
        if (inferIndex != -1) {
            newShapeArr[inferIndex] = size / newSize;
            newSize *= newShapeArr[inferIndex];
        }
        if (newSize != size) throw new IllegalArgumentException("Reshape size mismatch: " + size + " vs " + newSize);
        
        Shape newShape = Shape.of(newShapeArr);
        
        if (isContiguous(shape, strides)) {
            return new ViewResult(newShape, Strides.contiguous(newShape), offset, true);
        }
        
        // For non-contiguous, a robust algorithm checks if stride order is preserved.
        // For Phase 09, we return isView=false to trigger a fallback copy.
        return new ViewResult(newShape, Strides.contiguous(newShape), offset, false);
    }
    
    public static ViewResult transpose(Shape shape, Strides strides, long offset, int dim0, int dim1) {
        long[] dims = shape.dimensions();
        long[] strs = strides.values();
        
        long tmp = dims[dim0]; dims[dim0] = dims[dim1]; dims[dim1] = tmp;
        long tmpS = strs[dim0]; strs[dim0] = strs[dim1]; strs[dim1] = tmpS;
        
        return new ViewResult(Shape.of(dims), Strides.of(strs), offset, true);
    }
    
    public static ViewResult slice(Shape shape, Strides strides, long offset, int dim, long start, long end, long step) {
        if (start < 0) start += shape.dim(dim);
        if (end < 0) end += shape.dim(dim);
        if (start < 0 || end > shape.dim(dim) || start > end || step <= 0) {
            throw new IllegalArgumentException("Invalid slice parameters");
        }
        
        long[] dims = shape.dimensions();
        long[] strs = strides.values();
        
        long length = (end - start + step - 1) / step;
        dims[dim] = length;
        long newOffset = offset + start * strs[dim];
        strs[dim] = strs[dim] * step;
        
        return new ViewResult(Shape.of(dims), Strides.of(strs), newOffset, true);
    }
    
    public static ViewResult permute(Shape shape, Strides strides, long offset, int[] permDims) {
        if (permDims.length != shape.rank()) throw new IllegalArgumentException("Permute length mismatch");
        long[] newDims = new long[permDims.length];
        long[] newStrs = new long[permDims.length];
        for (int i = 0; i < permDims.length; i++) {
            newDims[i] = shape.dim(permDims[i]);
            newStrs[i] = strides.stride(permDims[i]);
        }
        return new ViewResult(Shape.of(newDims), Strides.of(newStrs), offset, true);
    }
    
    public static ViewResult expand(Shape shape, Strides strides, long offset, long[] newShapeArr) {
        long[] oldDims = shape.dimensions();
        long[] oldStrs = strides.values();
        long[] newDims = new long[newShapeArr.length];
        long[] newStrs = new long[newShapeArr.length];
        
        int rankDiff = newShapeArr.length - oldDims.length;
        if (rankDiff < 0) throw new IllegalArgumentException("Cannot expand to lower rank");
        
        for (int i = 0; i < newShapeArr.length; i++) {
            newDims[i] = newShapeArr[i];
            if (i < rankDiff) {
                newStrs[i] = 0;
            } else {
                int oldIdx = i - rankDiff;
                if (oldDims[oldIdx] == 1 && newShapeArr[i] > 1) {
                    newStrs[i] = 0;
                } else if (oldDims[oldIdx] == newShapeArr[i]) {
                    newStrs[i] = oldStrs[oldIdx];
                } else {
                    throw new IllegalArgumentException("Invalid expand dimension " + newShapeArr[i] + " at " + i);
                }
            }
        }
        return new ViewResult(Shape.of(newDims), Strides.of(newStrs), offset, true);
    }

    public static class ViewResult {
        public final Shape shape;
        public final Strides strides;
        public final long offset;
        public final boolean isView;
        public ViewResult(Shape s, Strides st, long o, boolean v) {
            this.shape = s; this.strides = st; this.offset = o; this.isView = v;
        }
    }
}
