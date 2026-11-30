import re,glob,os
t=open('lakefile.lean').read()
have=set(re.findall(r'`«([^»]+)»',t))
files=sorted(os.path.basename(f)[:-5] for f in glob.glob('formal/*.lean'))
miss=[f for f in files if f not in have]
if miss:
    m=re.search(r'(roots := #\[\n.*?`«[^»]+»)(\n\s*\])',t,re.S)
    add="".join(",\n    `«%s»"%n for n in miss)
    t=t[:m.end(1)]+add+t[m.end(1):]
    open('lakefile.lean','w').write(t)
have=set(re.findall(r'`«([^»]+)»',open('lakefile.lean').read()))
print("added",len(miss),"| roots",len(have),"files",len(files),"unregistered",len(set(files)-have),"extra",len(have-set(files)))
