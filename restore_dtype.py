import os
import re

with open('bundle_java.txt', 'r', encoding='utf-8') as f:
    bundle = f.read()

files = bundle.split('--- ')
for f in files:
    if not f.strip(): continue
    parts = f.split(' ---', 1)
    if len(parts) == 2:
        path = parts[0].strip()
        content = parts[1].lstrip()
        if 'DType.java' in path:
            print(f"Restoring {path}...")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, 'w', encoding='utf-8') as out:
                out.write(content)