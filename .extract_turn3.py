import json
path='/disk/u/zikai/.claude/projects/-disk-u-zikai-nnsight/7851435d-32c4-4ce4-b567-faec977c5768.jsonl'
lines=[json.loads(l) for l in open(path) if l.strip()]

def text_of(o):
    msg=o.get('message',o)
    c=msg.get('content')
    out=[]
    if isinstance(c,list):
        for b in c:
            if isinstance(b,dict) and b.get('type')=='text':
                out.append(b.get('text',''))
    return '\n'.join(out)

print('==== LAST ASSISTANT TEXT (idx 121) ====')
print(text_of(lines[121]))
print('\n\n==== ASSISTANT TEXT idx 94 ====')
print(text_of(lines[94]))

print('\n\n==== last-prompt entries ====')
for i,o in enumerate(lines):
    if o.get('type')=='last-prompt':
        print(i, repr(json.dumps(o)[:500]))

print('\n\n==== user idx6 ====')
print(repr(lines[6].get('message',lines[6]).get('content'))[:800])
