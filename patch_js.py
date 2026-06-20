import re

filepath = r'e:\brain-segmentation-pytorch-master\Front end\dist\assets\index-D4GuM2Nt.js'
with open(filepath, 'r', encoding='utf-8') as f:
    content = f.read()

target = 'placeholder:"Attending physician"'
replacement = 'placeholder:"Attending doctor"'

if target in content:
    content = content.replace(target, replacement)
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)
    print("SUCCESS: Javascript patched explicitly.")
else:
    print("ERROR: Target string not found!")
