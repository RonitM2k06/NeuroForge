import os
import re
from collections import defaultdict

java_files = []
for root, dirs, files in os.walk('.'):
    if '.git' in root or 'build' in root or '.gradle' in root: continue
    for f in files:
        if f.endswith('.java'): java_files.append(os.path.join(root, f))

class_lengths = {}
long_methods = []
thread_safety_hits = defaultdict(list)
panama_hits = defaultdict(list)
vector_hits = defaultdict(list)
autograd_hits = defaultdict(list)
numerical_hits = defaultdict(list)

for file in java_files:
    with open(file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        class_lengths[file] = len(lines)
        
        in_method = False
        method_name = ""
        method_len = 0
        
        for i, line in enumerate(lines):
            # Very naive method detection
            if re.search(r'(public|private|protected)\s+[\w<>, \[\]]+\s+(\w+)\s*\(', line) and '{' in line:
                in_method = True
                method_name = line.strip()
                method_len = 0
            if in_method:
                method_len += 1
                if '}' in line and method_len > 30:
                    long_methods.append((file, method_name, method_len))
                    in_method = False
            
            # Thread safety
            if any(k in line for k in ['Atomic', 'synchronized', 'ReentrantLock', 'volatile', 'ThreadLocal', 'CountDownLatch']):
                thread_safety_hits[file].append(i+1)
            
            # Panama
            if any(k in line for k in ['MemorySegment', 'Arena', 'ValueLayout', 'MethodHandle', 'Linker']):
                panama_hits[file].append(i+1)
                
            # Vector API
            if any(k in line for k in ['VectorSpecies', 'FloatVector', 'IntVector', 'DoubleVector', 'intoMemorySegment']):
                vector_hits[file].append(i+1)
                
            # Autograd
            if any(k in line for k in ['Gradient', 'backward', 'tape', 'Autograd', 'accumulate']):
                autograd_hits[file].append(i+1)
                
            # Numerical
            if any(k in line for k in ['stride', 'broadcast', 'shape', 'matmul', 'gemm', 'dot']):
                numerical_hits[file].append(i+1)

print("--- AUDIT RESULTS ---")
print(f"Total Java Files: {len(java_files)}")
print("\nGiant Classes (>150 lines):")
for f, l in sorted(class_lengths.items(), key=lambda x: x[1], reverse=True):
    if l > 150: print(f"  {f}: {l} lines")

print("\nLong Methods (>30 lines):")
for f, m, l in long_methods:
    print(f"  {f} - {m[:50]}... : {l} lines")

print("\nThread Safety Hotspots (files with most primitives):")
for f, hits in sorted(thread_safety_hits.items(), key=lambda x: len(x[1]), reverse=True)[:5]:
    print(f"  {f}: {len(hits)} occurrences")

print("\nPanama Usage:")
for f, hits in sorted(panama_hits.items(), key=lambda x: len(x[1]), reverse=True)[:5]:
    print(f"  {f}: {len(hits)} occurrences")
    
print("\nVector API Usage:")
for f, hits in sorted(vector_hits.items(), key=lambda x: len(x[1]), reverse=True)[:5]:
    print(f"  {f}: {len(hits)} occurrences")