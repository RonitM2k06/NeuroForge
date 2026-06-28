import os
import sys
import re

out_file = 'bundle_java.txt'
with open(out_file, 'w', encoding='utf-8') as outfile:
    for root, dirs, files in os.walk('.'):
        if '.git' in root or '.gradle' in root or 'build' in root:
            continue
        for file in files:
            if file.endswith('.java'):
                path = os.path.join(root, file)
                try:
                    with open(path, 'r', encoding='utf-8') as infile:
                        content = infile.read()
                        # strip single line and multi line comments
                        content = re.sub(r'//.*', '', content)
                        content = re.sub(r'/\*.*?\*/', '', content, flags=re.DOTALL)
                        # remove empty lines
                        content = '\n'.join([line for line in content.split('\n') if line.strip()])
                        outfile.write(f'\n--- {path} ---\n{content}\n')
                except Exception as e:
                    pass