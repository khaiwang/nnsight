import json
path='/disk/u/zikai/.claude/projects/-disk-u-zikai-nnsight/7851435d-32c4-4ce4-b567-faec977c5768.jsonl'
lines=[json.loads(l) for l in open(path) if l.strip()]
print('num lines', len(lines))
for i,o in enumerate(lines):
    msg=o.get('message',o)
    role=msg.get('role') or o.get('type')
    c=msg.get('content')
    kind=type(c).__name__
    blocks=''
    if isinstance(c,list):
        blocks=','.join(b.get('type','?') if isinstance(b,dict) else 'str' for b in c)
    print(i, o.get('type'), '|', role, '|', kind, '|', blocks)
