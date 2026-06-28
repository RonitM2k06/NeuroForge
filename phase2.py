import os
import re

for root, dirs, files in os.walk('.'):
    if '.git' in root or 'build' in root or '.gradle' in root or 'documentation' in root: continue
    for f in files:
        if f.endswith('.java'):
            path = os.path.join(root, f)
            with open(path, 'r', encoding='utf-8') as file:
                content = file.read()
                
            # Phase 2: Remove TODOs and FIXMEs
            content = re.sub(r'//\s*TODO.*', '', content)
            content = re.sub(r'//\s*FIXME.*', '', content)
            
            # Remove unused imports naively by checking if the class name appears elsewhere
            imports = re.findall(r'^import\s+([\w\.]+);', content, re.MULTILINE)
            for imp in imports:
                if 'neuroforge' not in imp and not imp.endswith('*'):
                    cls = imp.split('.')[-1]
                    # if class appears exactly once (in the import statement)
                    if content.count(cls) == 1:
                        content = re.sub(f'^import\\s+{imp};\\n', '', content, flags=re.MULTILINE)
            
            # Clean up double blank lines
            content = re.sub(r'\n{3,}', '\n\n', content)
            
            with open(path, 'w', encoding='utf-8') as file:
                file.write(content)
                
print("Phase 2 automated linting and cleanup complete.")