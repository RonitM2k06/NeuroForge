import os

with open('bundle_java.txt', 'r', encoding='utf-8') as f:
    bundle = f.read()

files = bundle.split('--- ')
expected = set()
for f in files:
    if not f.strip(): continue
    parts = f.split(' ---', 1)
    if len(parts) == 2:
        path = parts[0].strip()
        expected.add(os.path.normpath(path))

actual = set()
for root, dirs, files in os.walk('.'):
    if '.git' in root or 'build' in root or '.gradle' in root: continue
    for f in files:
        if f.endswith('.java'):
            actual.add(os.path.normpath(os.path.join(root, f)))

missing = expected - actual
print(f"Missing {len(missing)} files!")
for m in missing:
    print(m)