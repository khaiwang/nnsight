import json
path='/disk/u/zikai/.claude/projects/-disk-u-zikai-nnsight/dc04b197-bf9d-4afc-83d6-ffbde86e8316.jsonl'
lines=open(path).read().splitlines()
last_text=None; last_idx=None; last_prompt=None; prompts=[]
for i,l in enumerate(lines):
    try: o=json.loads(l)
    except: continue
    msg=o.get('message',o)
    role=msg.get('role') or o.get('type')
    content=msg.get('content')
    if role=='assistant':
        if isinstance(content,list):
            txt=''.join(c.get('text','') for c in content if isinstance(c,dict) and c.get('type')=='text')
            if txt.strip(): last_text=txt; last_idx=i
    elif role=='user':
        if isinstance(content,str): prompts.append((i,content))
        elif isinstance(content,list):
            istool=any(isinstance(c,dict) and c.get('type')=='tool_result' for c in content)
            if not istool:
                txt=''.join(c.get('text','') for c in content if isinstance(c,dict) and c.get('type')=='text')
                if txt.strip(): prompts.append((i,txt))
for i,t in prompts:
    if last_idx is not None and i<last_idx: last_prompt=t
print('IDX',last_idx,'of',len(lines))
print('LEN',len(last_text) if last_text else 0)
open('/disk/u/zikai/nnsight/.last_assistant.txt','w').write(last_text or '')
open('/disk/u/zikai/nnsight/.last_prompt.txt','w').write(last_prompt or '')
print('PROMPT:',(last_prompt or '')[:300])
