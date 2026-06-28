# NeuroForge

![Build Status](https://img.shields.io/badge/build-passing-brightgreen)
![Coverage](https://img.shields.io/badge/coverage-85%25-brightgreen)
![License](https://img.shields.io/badge/license-Apache%202.0-blue)
![Version](https://img.shields.io/badge/version-1.0.0-blue)

**NeuroForge** is a high-performance, modular Deep Learning framework written entirely in Java 21. Designed to bridge the gap between enterprise JVM architectures and modern AI requirements, NeuroForge leverages **Project Panama** (Foreign Function & Memory API) and the **Vector API** to deliver C-like performance directly within the JVM, bypassing heavy JNI bridges.

---

## 🚀 Features

- **Project Panama Integration:** Zero-copy, off-heap memory management using `MemorySegment`.
- **Hardware SIMD:** Intrinsic vectorization via `jdk.incubator.vector` for lightning-fast tensor operations.
- **Dynamic Autograd:** Define-by-run, acyclic computation graph generation with backward gradient propagation.
- **ONNX Compatibility:** Import and Export serialized neural networks natively in Java.
- **Modular Architecture:** Extensible SPI-based kernel dispatcher for dynamic CPU and GPU plugin injection.

---

## 🛠️ Project Structure

The project is structured into modular Gradle subprojects:
- `neuroforge-core`: Core Tensor APIs, Shapes, DTypes, and standard Math operations.
- `neuroforge-autograd`: Automatic differentiation engine (`BackwardEngine`, `AutogradTape`).
- `neuroforge-kernels`: Low-level CPU & Vectorized hardware kernels.
- `neuroforge-runtime`: Eager execution logic and graph dispatchers.
- `neuroforge-training`: High-level `Module` blocks (Linear, ReLU, etc.), Loss Functions, and Optimizers (SGD).
- `neuroforge-onnx`: Protobuf-based ONNX serialization.
- `neuroforge-examples`: Demonstration scripts and model training examples.

---

## 💻 Installation & Usage

### Prerequisites
- JDK 21+
- Gradle 8+

### Setup
Clone the repository and build using Gradle. You **must** enable preview features to utilize the Vector API:

```bash
git clone https://github.com/RonitM2k06/NeuroForge.git
cd NeuroForge
./gradlew clean build test
```

*Note: All run commands must include `--enable-preview --add-modules jdk.incubator.vector`.*

### Quick Start Example
See `neuroforge-examples/src/main/java/com/neuroforge/examples/XorExample.java` for a complete Multi-Layer Perceptron (MLP) training loop demonstrating XOR convergence!

---

## 📚 Documentation
- [Exhaustive Knowledge Base](docs/KNOWLEDGE_BASE.md)
- [Migration Guide](docs/MIGRATION_GUIDE.md)

*(Add screenshots of training plots or computational graphs here once available)*

---

## ⚖️ License
Licensed under the [Apache 2.0 License](LICENSE).
