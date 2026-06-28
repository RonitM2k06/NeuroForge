import os
import re

base_dir = r"C:\Users\ronit\Videos\Java_Projects\001_NeuroForge\neuroforge-core\src\main\java\com\neuroforge"

def cleanup_file(path, garbage, replacement=""):
    if not os.path.exists(path):
        return
    with open(path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Strip all garbage lines (they have leading spaces, so we'll just remove the whole string)
    content = content.replace(garbage, "")
    
    # Now put it back exactly once at the end before the last closing brace
    # Find the last closing brace
    last_brace_idx = content.rfind('}')
    if last_brace_idx != -1:
        content = content[:last_brace_idx] + "\n" + replacement + "\n" + content[last_brace_idx:]
        
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)

p9 = os.path.join(base_dir, r"core\storage\impl\RefCountingTensorStorage.java")
g9 = "    @Override public com.neuroforge.core.api.MemoryHandle handle() { return null; }\n"
cleanup_file(p9, g9, "    @Override public com.neuroforge.core.api.MemoryHandle handle() { return null; }")

p10 = os.path.join(base_dir, r"core\storage\panama\PanamaMemoryManager.java")
g10 = "    @Override public com.neuroforge.core.api.MemoryHandle allocate(long elements, com.neuroforge.core.DType dtype) { return null; }\n"
cleanup_file(p10, g10, "    @Override public com.neuroforge.core.api.MemoryHandle allocate(long elements, com.neuroforge.core.DType dtype) { return null; }")

p2 = os.path.join(base_dir, r"core\backend\vector\VectorKernelProvider.java")
g2 = """
    @Override public String name() { return "vector"; }
    @Override public int priority() { return 100; }
    @Override public void registerKernels(com.neuroforge.core.kernel.KernelRegistry registry) {}
    @Override public java.util.List<com.neuroforge.core.kernel.KernelDescriptor> provideKernels() { return java.util.Collections.emptyList(); }
"""
cleanup_file(p2, g2, g2.strip())

p7 = os.path.join(base_dir, r"core\kernel\DefaultKernelRegistry.java")
g7 = "    @Override public void register(com.neuroforge.core.kernel.KernelDescriptor desc) {}\n"
cleanup_file(p7, g7, "    @Override public void register(com.neuroforge.core.kernel.KernelDescriptor desc) {}")

p12 = os.path.join(base_dir, r"core\api\TensorBuilder.java")
g12 = "    TensorBuilder fill(float value);\n"
cleanup_file(p12, g12, "    TensorBuilder fill(float value);")
