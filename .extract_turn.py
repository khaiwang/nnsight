import json
path='/disk/u/zikai/.claude/projects/-disk-u-zikai-nnsight/ecdbf19f-a5b7-486a-8a03-c9c8f004c3e4.jsonl'
lines=open(path).read().splitlines()
msgs=[]
for l in lines:
    try:
        o=json.loads(l)
    except Exception:
        continue
    msgs.append(o)
ai=None
for i in range(len(msgs)-1,-1,-1):
    m=msgs[i].get('message',{})
    if m.get('role')=='assistant':
        ai=i; break
print('last assistant idx',ai,'of',len(msgs))
j=ai
while j>=0:
    m=msgs[j].get('message',{})
    if m.get('role')!='assistant':
        break
    j-=1
start=j+1
texts=[]
for k in range(start,ai+1):
    m=msgs[k].get('message',{})
    c=m.get('content')
    if isinstance(c,list):
        for b in c:
            if isinstance(b,dict) and b.get('type')=='text':
                texts.append(b['text'])
    elif isinstance(c,str):
        texts.append(c)
full='\n'.join(texts)
open('/disk/u/zikai/nnsight/.last_assistant.txt','w').write(full)
print('chars',len(full))
prompt=None
for k in range(start-1,-1,-1):
    m=msgs[k].get('message',{})
    if m.get('role')!='user':
        continue
    c=m.get('content')
    txt=None
    if isinstance(c,str):
        txt=c
    elif isinstance(c,list):
        parts=[]
        is_tool=False
        for b in c:
            if isinstance(b,dict):
                if b.get('type')=='tool_result':
                    is_tool=True
                elif b.get('type')=='text':
                    parts.append(b['text'])
            elif isinstance(b,str):
                parts.append(b)
        if is_tool:
            continue
        txt='\n'.join(parts)
    if txt and txt.strip():
        prompt=txt; break
open('/disk/u/zikai/nnsight/.last_prompt.txt','w').write(prompt or '')
print('prompt chars',len(prompt or ''))
