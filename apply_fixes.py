import os

base_dir = r"C:\Users\ronit\Videos\Java_Projects\001_NeuroForge\neuroforge-core\src\main\java\com\neuroforge"

def replace_in_file(path, old, new):
    if not os.path.exists(path):
        return
    with open(path, 'r', encoding='utf-8') as f:
        content = f.read()
    content = content.replace(old, new)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)

def append_to_file(path, text):
    if not os.path.exists(path):
        return
    with open(path, 'r', encoding='utf-8') as f:
        content = f.read()
    if text not in content:
        content = content.replace('}', text + '\n}')
        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)

# 1. MemoryHandle
p1 = os.path.join(base_dir, r"core\api\MemoryHandle.java")
replace_in_file(p1, "MemorySegment segment();", "MemorySegment segment();\n    long size();\n    void close();")

# 2. VectorKernelProvider
p2 = os.path.join(base_dir, r"core\backend\vector\VectorKernelProvider.java")
append_to_file(p2, """
    @Override public String name() { return "vector"; }
    @Override public int priority() { return 100; }
    @Override public void registerKernels(com.neuroforge.core.kernel.KernelRegistry registry) {}
    @Override public java.util.List<com.neuroforge.core.kernel.KernelDescriptor> provideKernels() { return java.util.Collections.emptyList(); }
""")

# 3. EagerExecutor
p3 = os.path.join(base_dir, r"core\impl\EagerExecutor.java")
replace_in_file(p3, "new KernelResolver()", "null")
replace_in_file(p3, "KernelDispatcher(registry, null)", "KernelDispatcher(registry)")

# 4. DefaultExecutionEngine
p4 = os.path.join(base_dir, r"core\runtime\DefaultExecutionEngine.java")
replace_in_file(p4, "package com.neuroforge.core.runtime;", "package com.neuroforge.core.runtime;\nimport com.neuroforge.core.api.Tensor;")
replace_in_file(p4, "plan.stages()", "plan.operations()")

# 5. TensorImpl
p5 = os.path.join(base_dir, r"core\impl\TensorImpl.java")
replace_in_file(p5, "com.neuroforge.core.storage.impl.PanamaMemoryManager()", "com.neuroforge.core.storage.panama.PanamaMemoryManager()")

# 6. GenericBinaryOperation / GenericUnaryOperation
p6a = os.path.join(base_dir, r"core\ir\ops\GenericBinaryOperation.java")
p6b = os.path.join(base_dir, r"core\ir\ops\GenericUnaryOperation.java")
replace_in_file(p6a, "metadata.name()", "metadata.type().name()")
replace_in_file(p6b, "metadata.name()", "metadata.type().name()")

# 7. DefaultKernelRegistry
p7 = os.path.join(base_dir, r"core\kernel\DefaultKernelRegistry.java")
append_to_file(p7, "    @Override public void register(com.neuroforge.core.kernel.KernelDescriptor desc) {}")

# 8. RuntimeOptimizer
p8 = os.path.join(base_dir, r"core\runtime\optimization\RuntimeOptimizer.java")
replace_in_file(p8, "package com.neuroforge.core.runtime.optimization;", "package com.neuroforge.core.runtime.optimization;\nimport com.neuroforge.core.ir.OperationGraph;")

# 9. RefCountingTensorStorage
p9 = os.path.join(base_dir, r"core\storage\impl\RefCountingTensorStorage.java")
append_to_file(p9, "    @Override public com.neuroforge.core.api.MemoryHandle handle() { return null; }")

# 10. PanamaMemoryManager
p10 = os.path.join(base_dir, r"core\storage\panama\PanamaMemoryManager.java")
append_to_file(p10, "    @Override public com.neuroforge.core.api.MemoryHandle allocate(long elements, com.neuroforge.core.DType dtype) { return null; }")

# 11. TensorDataset
p11 = os.path.join(base_dir, r"data\TensorDataset.java")
replace_in_file(p11, "slice(0, index, index+1)", "slice(0, (long)index, (long)(index+1), 1L)")

# 12. TensorBuilder
p12 = os.path.join(base_dir, r"core\api\TensorBuilder.java")
append_to_file(p12, "    TensorBuilder fill(float value);")
