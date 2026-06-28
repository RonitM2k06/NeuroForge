# NeuroForge Knowledge Base
**Version 1.0.0-RC1**

This document serves as an exhaustive technical knowledge dump for the NeuroForge project. It is intended for senior software engineers, AI researchers, and Large Language Models (LLMs) to fully comprehend the project's architecture, memory models, mathematical implementations, and design philosophy without needing to read the source code.

---

## 1. Project Overview

### Purpose
NeuroForge is a high-performance, modular Deep Learning framework written entirely in Java 21. It provides a purely native-Java ecosystem for defining, training, and running neural networks. 

### Motivation
Historically, doing Deep Learning in Java required heavy, brittle JNI (Java Native Interface) bridges to C++ libraries like libtorch or TensorFlow. These bridges introduce serialization overhead, complex build matrices across operating systems, and deployment nightmares. NeuroForge was created to eliminate the JNI gap by leveraging modern Java features to achieve C-like performance natively on the JVM.

### Design Philosophy
- **Define-by-Run:** Similar to PyTorch, NeuroForge uses a dynamic, eager-execution graph.
- **Zero-Copy Memory:** Arrays are not copied back and forth between the JVM heap and native memory; everything lives in off-heap memory.
- **Java-First:** NeuroForge refuses to rely on native C++ compilation steps for its core CPU execution engine.

### Goals
- Achieve maximum CPU performance using JVM SIMD intrinsics.
- Provide a PyTorch-like API for Java developers.
- Maintain absolute cross-platform compatibility (Write Once, Run Anywhere).

### Non-Goals
- Replacing PyTorch/TensorFlow for massive multi-node distributed cluster training.
- Providing high-level pre-trained models out of the box (e.g., HuggingFace transformers).

---

## 2. High-Level Architecture

NeuroForge is structured as a modular Gradle multi-project build. Each module has a strict boundary to prevent dependency bleed.

### Modules
1. **`neuroforge-core`**: The absolute foundation. Contains `Tensor`, `Shape`, `DType`, Memory Managers, hardware-agnostic kernel interfaces, and the core CPU/Vector backends.
2. **`neuroforge-autograd`**: The automatic differentiation engine. Contains `AutogradTape`, `BackwardEngine`, and `GradientNode`. Separated to allow inference-only deployments without autograd overhead.
3. **`neuroforge-kernels`**: Hardware-specific kernel implementations (e.g., SIMD loop unrolling definitions).
4. **`neuroforge-runtime`**: The eager execution engine that routes Tensor operations to the correct backend kernel via SPI (Service Provider Interface).
5. **`neuroforge-training`**: High-level abstractions including `Module` (Layers), Optimizers (`SGD`, `Adam`), and Loss Functions (`MSELoss`).
6. **`neuroforge-onnx`**: Handles importing and exporting ONNX (Open Neural Network Exchange) protobuf files for interoperability with Python.
7. **`neuroforge-benchmarks`**: JMH (Java Microbenchmark Harness) payloads for performance validation.
8. **`neuroforge-compiler`**: A placeholder/stub module for future AOT (Ahead-of-Time) graph compilation features.
9. **`neuroforge-examples`**: Contains executable demonstration scripts (like `XorExample.java`).

### Dependency Graph
`examples` -> depends on `training`, `core`, `runtime`
`training` -> depends on `autograd`, `core`
`autograd` -> depends on `core`
`runtime` -> depends on `kernels`, `core`
`onnx` -> depends on `core`

---

## 3. Complete Folder Structure

### `neuroforge-core/src/main/java/com/neuroforge/core/`
- **`api/`**: Public interfaces (`Tensor`, `Device`, `MemoryManager`).
- **`impl/`**: Internal implementations (`TensorImpl`, `DefaultTensorFactory`).
- **`storage/`**: Off-heap memory abstraction implementations (`PanamaMemoryManager`).
- **`backend/cpu/`**: Pure Java scalar fallback kernels (`AbstractCpuKernel`, `BinaryKernel`).
- **`backend/vector/`**: SIMD optimized kernels utilizing `jdk.incubator.vector`.
- **`backend/vector/ops/`**: Specific SIMD operator implementations (`VectorAddKernel`, `VectorGemmKernel`).
- **`Shape.java`**: Immutable record representing N-dimensional tensor bounds.
- **`DType.java`**: Enum representing precision (`FLOAT32`).

### `neuroforge-training/src/main/java/com/neuroforge/nn/`
- **`modules/`**: Contains neural network layers (`Linear`, `ReLU`, `Sequential`).
- **`optim/`**: Contains parameter updaters (`SGD`, `Adam`).
- **`loss/`**: Contains cost functions (`MSELoss`).

---

## 4. Core Engine

### Tensor Implementation
The `Tensor` interface is the fundamental currency of NeuroForge. `TensorImpl` backs this interface, holding:
1. `Shape`: The dimensional bounds.
2. `DType`: The numeric precision.
3. `StorageHandle`: A pointer to the raw off-heap memory.
4. `GradientNode` (Optional): A reference to the computational graph history.

### Memory Management
NeuroForge entirely bypasses the JVM Garbage Collector for massive data arrays. 
- It uses Project Panama's `MemorySegment` to allocate contiguous blocks of raw RAM.
- Tensors must be closed or rely on `java.lang.ref.Cleaner` (planned future) to avoid native memory leaks.

### Shapes and Broadcasting
Shapes are contiguous. If `Tensor A` is `[1, 512]` and `Tensor B` is `[512, 512]`, NeuroForge supports implicit broadcasting, theoretically expanding `A` to match `B` without allocating a new array.

### Computational Graph (Dynamic Autograd)
NeuroForge utilizes an eager, tape-based automatic differentiation engine.
- Every operation (e.g., `a.add(b)`) checks if `a` or `b` requires gradients.
- If true, a `GradientNode` is created. This node stores the input tensors, the mathematical operation performed, and a lambda function describing how to compute the local derivative.
- The `BackwardEngine` performs a topological sort from the scalar loss backward to the leaf tensors, accumulating gradients via the chain rule.

---

## 5. Neural Network Components

### `Module` (Base Class)
All layers inherit from `Module`. A module holds parameters and sub-modules, and defines a `forward(Tensor...)` pass.

### `Linear` (Dense Layer)
- **Forward Pass:** `output = input @ weights + bias`.
- **Parameter Storage:** 
  - `weights`: Shape `[inFeatures, outFeatures]`.
  - `bias`: Shape `[outFeatures]`.
- **Initialization:** Uses scaled random initialization (`Kaiming/He` or dynamically scaled symmetric noise) to prevent "dying" activations.
- **Design Decision:** The weight matrix is intentionally stored as `[in, out]` rather than `[out, in]`. This avoids a runtime `.transpose()` call during the forward pass. Transposed views break contiguous memory layouts and disrupt autograd tracking in NeuroForge v1.0.

### `Sequential`
A container block that pipelines `[Layer1 -> Layer2 -> Layer3]`.

### `Dropout`
Zeros out elements with probability `p`. During training, active elements are scaled by `1 / (1 - p)` to maintain the expected sum, avoiding the need to scale down during inference.

### `LayerNorm`
Computes the mean and variance across the feature dimension, normalizes the tensor, and applies a learned affine transform (`gamma`, `beta`).

---

## 6. Optimizers

### `SGD` (Stochastic Gradient Descent)
- **Implementation:** Iterates over all `Module` parameters.
- **Equation:** `param = param - (learningRate * gradient)`.
- **In-place optimization:** SGD uses an in-place `.sub_()` or direct `MemorySegment` mutation to avoid allocating a brand new tensor for every parameter during every epoch, drastically reducing GC pressure.

### `Adam`
- Maintains first moment (momentum) and second moment (RMSprop) moving averages.
- State tensors match the exact shape of their respective parameters, temporarily doubling/tripling the memory footprint.

---

## 7. Loss Functions

### `MSELoss` (Mean Squared Error)
- **Mathematical Equation:** `Loss = mean((predictions - targets)^2)`
- **Implementation:** 
  1. Computes `diff = predictions.sub(targets)`.
  2. Computes `sq = diff.mul(diff)`.
  3. Computes `mean(sq)`.
- **Memory Footprint:** Allocates an intermediate `diff` tensor of the batch size.

---

## 8. Activation Functions

### `ReLU` (Rectified Linear Unit)
- **Equation:** `max(0, x)`
- **Derivative:** `1` if `x > 0` else `0`.
- **Numerical Stability:** Requires careful weight initialization. If learning rates are too high, parameters shift deeply negative, causing the gradient to permanently zero out (Dying ReLU).

### `Sigmoid` / `Tanh` / `GELU`
Standard non-linearities mapped directly through SIMD unary operators or scalar Math fallbacks.

---

## 9. Project Panama Integration

### Foreign Function & Memory API (FFM)
Introduced in Java 21, the FFM API replaces `sun.misc.Unsafe` and `ByteBuffer`.
- **`MemorySegment`**: NeuroForge's primary data structure. It points to an off-heap memory region.
- **`Arena`**: Scoped allocation. Memory allocated in an `Arena` is freed the moment the arena closes. NeuroForge uses a global/shared arena for persistent weights and localized arenas for temporary graph activations.
- **Why Panama?** Native JNI requires crossing the Java-to-C boundary, which carries a ~10-20ns overhead per call. Panama's linkers and segments compile down to raw assembly, offering zero-overhead native memory access.

---

## 10. Java Vector API

### SIMD Implementation
NeuroForge implements Single Instruction, Multiple Data (SIMD) hardware acceleration directly in Java via `jdk.incubator.vector`.

### VectorSpecies & Lanes
- The backend queries `FloatVector.SPECIES_PREFERRED`, which detects the CPU's register size (e.g., 256-bit AVX2, 512-bit AVX-512, or 128-bit NEON).
- This allows processing 4, 8, or 16 floats per CPU clock cycle.

### Tail Handling (Masks)
When a tensor's size is not a perfect multiple of the SIMD lane width, the remaining trailing elements must be processed carefully.
- Instead of relying on a slow scalar fallback loop, NeuroForge uses `SPECIES.indexInRange(j, N)` to generate a boolean `VectorMask`. 
- The SIMD hardware executes a masked store, safely ignoring out-of-bounds lanes without causing segmentation faults.

---

## 11. Hardware Dispatch

### SPI (Service Provider Interface)
NeuroForge dynamically discovers available hardware kernels at runtime using `java.util.ServiceLoader`.
- `VectorKernelRegistry` supplies SIMD-accelerated implementations (e.g., `VectorGemmKernel`).
- If a vector kernel cannot handle a specific data type or shape, the system seamlessly falls back to a pure Java `AbstractCpuKernel`.
- **Future Expansion:** A `CudaKernelRegistry` can be dropped into the classpath later, instantly granting GPU support without core engine rewrites.

---

## 12. Training Pipeline

### Execution Flow
1. **Model Instantiation:** A `Sequential` module is created. Weights are allocated in off-heap Panama memory.
2. **Optimizer Init:** An `SGD` optimizer is bound to the module's parameters.
3. **Data Loading:** Input `X` and target `Y` tensors are created.
4. **Zero Gradients:** `optim.zeroGrad()` traverses all parameters and nullifies their `.grad()` tensors.
5. **Forward Propagation:** `model.forward(X)` executes. The Autograd engine secretly records a `GradientNode` for the Matrix Multiplication and ReLU operations.
6. **Loss Computation:** `MSELoss.forward(preds, Y)` calculates the scalar loss.
7. **Backpropagation:** `loss.backward()` triggers the `BackwardEngine`. It topologically sorts the graph, passing a gradient of `1.0` backward, executing the derivative lambdas to populate `.grad()` fields.
8. **Optimizer Step:** `optim.step()` applies the gradients to the weights in-place.

---

## 13. Example Projects

### `XorExample.java`
- **Purpose:** Proves that the framework's dense layers, ReLU activations, and Autograd backpropagation mathematically work on non-linear problems.
- **Architecture:** 2 Input -> 8 Hidden (ReLU) -> 1 Output (Linear).
- **Hyperparameters:** Learning Rate = `0.05`.
- **Expected Output:** Loss starts at ~0.6 and exponentially decays to near `1e-13`.

---

## 14. Testing

### Validation Strategy
NeuroForge's test suite lives under `src/test/java`.
- **`TrainTest.java`**: The holy grail of the test suite. It executes an end-to-end MLP training loop on the XOR problem. The test fails if `finalLoss >= 0.05f`, guaranteeing that gradients flow correctly through the entire engine.
- **`ModuleTest.java`**: Verifies that `Sequential`, `Linear`, and state-toggling (train vs eval mode) behave correctly.
- **`AutogradTest.java`**: Manually inspects gradient nodes and chain rule math logic.
- **`TensorSemanticsTest.java`**: Validates Panama memory allocation bounds.

---

## 15. Performance Optimizations

1. **Vector Mask Tail Loops:** Eliminates slow scalar execution for unaligned tensor boundaries.
2. **In-place Optimizers:** Overwrites `MemorySegment` bytes directly rather than creating garbage arrays, heavily reducing GC pauses.
3. **Contiguous Memory Enforcement:** Forces data to remain densely packed, ensuring CPU cache locality during matrix multiplication (`GEMM`).
4. **Avoided Transpose:** Modifying the Linear layer to store weights as `[In, Out]` skips a massive `O(N^2)` memory re-mapping step.

---

## 16. Error Handling

- **Assertions:** Framework internally uses `assert` statements (e.g., asserting shape matrices match before GEMM operations).
- **Exceptions:** Standard `IllegalArgumentException` is thrown for shape mismatches. 
- **Memory Checks:** Panama intrinsically checks bounds before reading/writing a `MemorySegment`, throwing an `IndexOutOfBoundsException` instead of hard-crashing the JVM with a Segfault.

---

## 17. Build System

- **Gradle 8+:** The build engine.
- **Subprojects:** Managed via `settings.gradle`.
- **JVM Args:** Because Panama and Vector are incubating, the build forces `--enable-preview` and `--add-modules jdk.incubator.vector` in all `compileJava` and `test` tasks.

---

## 18. Future Roadmap

- **GPU Offloading (CUDA):** Implement JNI wrappers around `libcublas` and `libcudnn` for Nvidia GPU support.
- **FP16 / Bfloat16 Support:** Halve memory usage and double throughput on supported hardware.
- **FlashAttention:** Optimize Transformer operations.
- **Memory Cleaners:** Integrate `java.lang.ref.Cleaner` to completely automate off-heap memory deallocation.

---

## 19. Design Decisions

1. **Why Java?** Enterprise environments already run JVMs. Python ML deployments require secondary containers (Flask/FastAPI over PyTorch). NeuroForge allows ML in the same memory space as the business logic.
2. **Why Vector API instead of JNI/C++?** JNI is brittle. The Vector API provides raw assembly SIMD performance while remaining 100% pure Java.
3. **Eager Execution:** Lazy graphs (like TF 1.0) are inherently difficult to debug. Eager execution allows developers to use standard Java `System.out.println()` to inspect tensors mid-flight.

---

## 20. Glossary

- **Autograd:** Automatic Differentiation. Calculates calculus derivatives via the chain rule.
- **FFM:** Foreign Function & Memory API (Project Panama).
- **JMH:** Java Microbenchmark Harness.
- **ONNX:** Open Neural Network Exchange. A standard format for ML models.
- **SIMD:** Single Instruction, Multiple Data. Hardware vectorization.
- **SPI:** Service Provider Interface. Java's plugin architecture.
- **Tensor:** An N-dimensional matrix of numerical data.

---

## Complete Execution Flow (End-to-End Walkthrough)

### Scenario: Training a 2-Layer MLP on XOR

1. **Initialization:**
   - The user calls `new Sequential(new Linear(2, 8), new ReLU(), new Linear(8, 1))`.
   - `Linear(2, 8)` instantiates a `Tensor` of shape `[2, 8]` for weights.
   - `DefaultTensorFactory` triggers `PanamaMemoryManager` to allocate a `MemorySegment` of `2 * 8 * 4 bytes (FLOAT32) = 64 bytes`.
   - Weights are populated via a random Gaussian distribution using `MemorySegment.setAtIndex()`.

2. **Forward Pass (`model.forward(X)`):**
   - The `Sequential` module passes `X` to the first `Linear` layer.
   - `Linear` extracts `X` and its `weights`.
   - It calls `X.matmul(weights)`.
   - `KernelDispatcher` routes the operation to `VectorGemmKernel`.
   - `VectorGemmKernel` extracts the `MemorySegments`, reads the floats into AVX/NEON registers using `FloatVector.fromMemorySegment`, multiplies them, and stores the result in a new `output` tensor.
   - The Autograd Engine wraps the `output` in a `GradientNode`, saving references to `X` and `weights`, and storing a lambda: `grad -> X.transpose().matmul(grad)`.
   - `output` is passed into `ReLU`. The `VectorReluKernel` executes `max(0, val)`.
   - Another `GradientNode` is attached.
   - The output reaches the final `Linear` layer.

3. **Loss Computation:**
   - `MSELoss.forward(preds, Y)` calculates the scalar difference.
   - A final `GradientNode` is attached to the scalar loss tensor.

4. **Backpropagation (`loss.backward()`):**
   - `loss.backward()` initializes a `grad` tensor of `[1.0]`.
   - `BackwardEngine` performs a topological sort on the graph, identifying the exact order of operations.
   - It walks backward:
     - MSE derivative lambda executes.
     - Final Linear derivative lambda executes, updating `weights.grad()`.
     - ReLU derivative lambda executes (setting gradient to 0 for negative inputs).
     - First Linear derivative lambda executes, updating its `weights.grad()`.

5. **Optimization (`optim.step()`):**
   - The `SGD` optimizer iterates through `Linear 1` and `Linear 2` parameters.
   - It retrieves `param.storage().segment()` and `param.grad().storage().segment()`.
   - It loops over the segment bytes: `param_val = param_val - (0.05 * grad_val)`.
   - The weights are modified strictly in-place.

6. **Cleanup:**
   - The training loop clears `.grad()` fields via `optim.zeroGrad()`.
   - The eager graph references are dropped, making the temporary activation tensors eligible for JVM Garbage Collection.

---
*End of Knowledge Base*
