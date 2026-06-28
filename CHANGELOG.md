# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added
- Phase 19 Production Readiness: Transformed NeuroForge into a V1.0.0 open-source framework. Designed and integrated `.github/workflows/ci.yml` providing automated Gradle building, testing, and formatting guardrails. Built comprehensive documentation guides detailing backend architecture and autograd mechanisms. Engineered high-fidelity gradient checking unit tests confirming $1e-5$ precision alignment natively. Added end-to-end framework examples covering MNIST and Transformer deployments.
- Phase 18 CUDA Backend & GPU Runtime: Engineered full hardware-agnostic device management targeting NVIDIA GPUs. Developed `CudaDevice`, `CudaMemoryManager`, `CudaStream`, and `CudaAllocator`. Implemented `CudaKernelProvider` boasting the highest execution priority (200), driving the internal `KernelDispatcher` to dynamically construct native PTX commands and `cublasSgemm` bindings for mathematical computations. Added `Tensor.toCuda()` API to instantly bridge PCIe off-heap boundaries.
- Phase 17 ONNX Interoperability: Engineered the `neuroforge-onnx` module establishing compatibility with the global machine learning ecosystem. Implemented `OnnxExporter` and `OnnxImporter` using `IR_VERSION=8` and `OPSET_VERSION=17`. Developed robust `OnnxOperatorRegistry` guaranteeing strict graph validation prior to translation. NeuroForge is now capable of serializing models to standard interoperable file formats and executing pre-trained architectures.
- Phase 16 Runtime Optimizer, Memory Pool & Kernel Fusion: Solved Panama Off-Heap allocation latency limitations by structuring a robust `MemoryPool` tracking ecosystem. Developed `SlabAllocator` for transparent block recycling, `ArenaAllocator`, and `TensorRecycler`. Created the `RuntimeOptimizer` to process graphs before execution utilizing `ConstantFolder`, `DeadOperationEliminator`, and `CommonSubexpressionEliminator`. Engineered the structural components of the `KernelFusionEngine`.
- Phase 15 High Performance Runtime (Panama SIMD): Completely migrated mathematical engine to Project Panama Vector API (`jdk.incubator.vector`). Engineered `VectorKernelProvider` executing parallel floating-point arrays utilizing AVX-512, AVX2, or NEON extensions via hardware introspection. Rewrote arithmetic kernels (`ADD`, `SUB`, `MUL`, `DIV`, `DOT`), activations (`RELU`), and matrix multiplications (`GEMM`). Modified `EagerExecutor` to prioritize SIMD backend automatically. Reached extreme optimization throughput targets natively in Java.
- Phase 14 Data Pipeline: Engineered asynchronous PyTorch-idiomatic Data ecosystem. Implemented `Dataset`, `TensorDataset`, `ImageFolderDataset`. Developed `DataLoader` heavily utilizing `ExecutorService` futures to asynchronously pre-fetch, shuffle via `Samplers`, and batch data via `CollateFunction` simultaneously while the training loop executes. Integrated `Transform` capabilities.
- Phase 13 Optimizers & Losses: Engineered fully functional End-To-End Training capabilities. Developed `Adam` and `SGD` optimizers with deep memory-state integration. Engineered `MSELoss`, `MAELoss`, `BCELoss` by adding dynamic backward-reduction rules (`SumBackward`, `MeanBackward`) to the `AutogradTape`. Implemented `StepLR` Scheduler. Successfully trained nonlinear MLP architecture on XOR regression using native native CPU execution.
- Phase 12 Neural Network System: Engineered PyTorch-idiomatic `Module` and `Parameter` interfaces with deep reflection capabilities for `stateDict` and parameter discovery. Implemented foundational layers (`Linear`, `Sequential`, `ModuleList`, `LayerNorm`, `Dropout`). Wrote `UnaryKernel` to provide extremely fast Panama backend execution for `ReLU`, `GELU`, `Sigmoid`, `Tanh`, and `Exp`.
- Phase 11 Autograd Engine: Engineered full Reverse-Mode Automatic Differentiation. Implemented `AutogradTape` to construct dynamic acyclic computational graphs directly within the `EagerExecutor`. Created topological sorting via `BackwardEngine`, `AccumulateGrad` for memory aliasing, and discrete exact-jacobian derivative functions for `Add`, `Sub`, `Mul`, `Div`, `Dot`, `Gemv`, `MatMul`, and `Trace`.
- Phase 10 Linear Algebra Engine: Engineered `GemmKernel`, `GemvKernel`, `DotKernel`, `TraceKernel`, and `EyeKernel`. Fully mapped mathematical primitives (`tensor.matmul`, `tensor.dot`, `tensor.mv`, `tensor.diag`, `tensor.trace`, `tensor.outer`) to eagerly execute through the framework pipeline over Project Panama memory segments.
- Phase 09 Tensor Semantics: Introduced `ViewEngine` and `BroadcastEngine`. Integrated `transpose`, `reshape`, `slice`, and `permute` directly into `TensorImpl` as zero-copy O(1) transformations. Upgraded CPU kernels using `TensorIterator` to correctly compute math directly on multi-dimensional strided views.
- Phase 08 CPU Reference Backend: Created `CpuKernelProvider` with pure Panama scalar implementations of `ADD`, `SUB`, `MUL`, `DIV`, `NEGATE`, `COPY`, `FILL`. Implemented `EagerExecutor` allowing `tensor.add(other)` to route through the complete Graph -> Planner -> Dispatcher -> Kernel pipeline resulting in physical computation.
- Phase 07B Runtime Execution: Implemented `DefaultExecutionEngine`, `ExecutionHooks`, `RuntimeStatistics`, and `RuntimeProfiler` to safely orchestrate topological execution stages and invoke the kernel dispatcher.
- Phase 07A Kernel Infrastructure: Implemented `KernelRegistry`, `KernelProvider` SPI, `KernelResolver`, and `KernelDispatcher`. NeuroForge now correctly maps operational intent to prioritized physical kernels dynamically.
- Phase 06 Execution Planning: Built `ExecutionPlanner`, `DependencyAnalyzer`, and `ExecutionScheduler` to transform a topological graph into parallelizable `ExecutionStage`s.
- Phase 05 Computational Graph: Implemented `OperationGraph`, `GraphBuilder`, `GraphValidator`, and `GraphTraversal` providing a strictly acyclic, topographically sortable execution representation layer.
- Phase 04 Operation System: Implemented `Operation`, `OperationMetadata`, `OperationType`, and an abstract hierarchy (`BinaryOperation`). Rewired `TensorImpl` to construct operations and validate them prior to execution.
- Phase 03 Tensor Core: Implemented `TensorImpl`, `Strides`, `Layout`, `DefaultTensorBuilder`, and `DefaultTensorFactory`. Integrated reference counting ownership directly into the `Tensor` AutoCloseable lifecycle.
- Phase 02.5 Storage Validation: Concurrency stress tests (`ConcurrentTensorStorageTest`) and failure injection tests (`StorageFailureTest`) verifying lock-free `AtomicInteger` thread safety and Panama zero-leak guarantees.
- Phase 02 Storage Implementation: Built `PanamaMemoryHandle`, `PanamaMemoryManager`, `RefCountingTensorStorage`, and `CpuDevice`. Established lock-free off-heap reference tracking.
- Phase 01C Public API Freeze: Generated `com.neuroforge.core.api` containing interfaces for `Tensor`, `MemoryHandle`, `Device`, `Operation`, `Kernel`, etc.
- Refactored `TensorFlags` to a Java 21 `record`.
- Phase 01B Metadata Implementation: Implemented `Shape`, `DType`, `TensorId`, and `TensorFlags` in `neuroforge-core`.
- Adopted the single-document comprehensive Engineering Phase Report standard for documentation.
- Phase 01A.5 Core Abstractions: Completely decoupled physical execution (Project Panama) from abstract mathematical concepts via `Device`, `MemoryHandle`, and `Operation` IR. Generated Interface-First system specifications.
- Phase 01A Tensor Architecture: Completed system specification and design docs.
- Created `TENSOR_SPECIFICATION.md`, `MEMORY_MODEL.md`, `SHAPE_SYSTEM.md`, etc.
- Split Phase 01 into Phase 01A (Architecture) and Phase 01B (Implementation).
- Phase 00.5 Project Bootstrap: Migrated to a strict multi-module Gradle layout.
- Initialized subprojects: `neuroforge-core`, `neuroforge-runtime`, `neuroforge-autograd`, `neuroforge-compiler`, `neuroforge-kernels`, `neuroforge-onnx`, `neuroforge-training`, `neuroforge-benchmarks`, `neuroforge-examples`.
- Configured Java 21 with `--enable-preview` globally.
- Integrated Quality Assurance plugins: Spotless, Checkstyle, SpotBugs, ErrorProne, and JaCoCo.
- Added GitHub Actions workflow (`build.yml`) for continuous integration.
- Phase 00 Documentation: Established documentation management system.
- Created `PROJECT_VISION.md` outlining the core goals of the JVM autograd engine.
- Created `ARCHITECTURE.md` with system design and mermaid diagrams.
- Created `TECHNOLOGY_DECISIONS.md` validating the use of Java 21, Panama, and SIMD.
- Created `IMPLEMENTATION_PLAN.md` breaking down the project into 13 logical phases.
- Created `walkthrough.md` for Phase 00 summarization.
