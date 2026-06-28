package com.neuroforge.core.ir;

import com.neuroforge.core.DType;
import com.neuroforge.core.Shape;
import com.neuroforge.core.api.Device;
import com.neuroforge.core.api.Operation;
import com.neuroforge.core.api.Tensor;
import com.neuroforge.core.device.cpu.CpuDevice;
import com.neuroforge.core.impl.DefaultTensorFactory;
import com.neuroforge.core.ir.ops.AddOperation;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class OperationValidationTest {

    @Test
    void testValidAddOperation() {
        Device device = CpuDevice.getInstance();
        Tensor t1 = DefaultTensorFactory.getInstance().zeros(Shape.of(10, 10), DType.FLOAT32, device);
        Tensor t2 = DefaultTensorFactory.getInstance().zeros(Shape.of(10, 10), DType.FLOAT32, device);

        OperationMetadata meta = new OperationMetadata(OperationId.generate(), OperationType.ADD, DType.FLOAT32, device, "add");
        Operation op = new AddOperation(meta, t1, t2);

        assertEquals(OperationType.ADD.name(), op.name());
        assertEquals(2, op.inputs().length);
    }

    @Test
    void testShapeMismatchValidation() {
        Device device = CpuDevice.getInstance();
        Tensor t1 = DefaultTensorFactory.getInstance().zeros(Shape.of(10, 10), DType.FLOAT32, device);
        Tensor t2 = DefaultTensorFactory.getInstance().zeros(Shape.of(5, 5), DType.FLOAT32, device);

        OperationMetadata meta = new OperationMetadata(OperationId.generate(), OperationType.ADD, DType.FLOAT32, device, "add");
        
        assertThrows(IllegalArgumentException.class, () -> new AddOperation(meta, t1, t2));
    }

    @Test
    void testDTypeMismatchValidation() {
        Device device = CpuDevice.getInstance();
        Tensor t1 = DefaultTensorFactory.getInstance().zeros(Shape.of(10, 10), DType.FLOAT32, device);
        Tensor t2 = DefaultTensorFactory.getInstance().zeros(Shape.of(10, 10), DType.INT32, device);

        OperationMetadata meta = new OperationMetadata(OperationId.generate(), OperationType.ADD, DType.FLOAT32, device, "add");

        assertThrows(IllegalArgumentException.class, () -> new AddOperation(meta, t1, t2));
    }
}
