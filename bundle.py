import os
import sys

out_file = 'bundle.txt'
with open(out_file, 'w', encoding='utf-8') as outfile:
    for root, dirs, files in os.walk('.'):
        if '.git' in root or '.gradle' in root or 'build' in root:
            continue
        for file in files:
            if file.endswith(('.java', '.gradle', '.md')):
                path = os.path.join(root, file)
                outfile.write(f'\n\n--- {path} ---\n\n')
                try:
                    with open(path, 'r', encoding='utf-8') as infile:
                        outfile.write(infile.read())
                except Exception as e:
                    outfile.write(f'Error reading file: {e}')