from pathlib import Path
from datetime import datetime, timezone
from collections import deque,Counter
import json, hashlib,time
import pandas as pd
from clstreamer.temporal_data import lines,BLOCK,IP,normalize,sha
from clstreamer.temporal import Event
from clstreamer.temporal_snapshots import event_token,serialize
run=Path('results/compaction-20261109'); raw=Path('data/compaction-20261109'); old=Path('results/temporal-20261109')
start=time.perf_counter()
bounds=pd.read_csv('data/temporal/bounds.csv',dtype={'first':str,'last':str})
previous=pd.read_csv(old/'entities.csv',dtype={'first':str,'last':str})
window=json.loads((old/'split_audit.json').read_text())['splits']['reserve']
pool=bounds[(bounds['first']>=window['start'])&(bounds['last']<window['end_exclusive'])&~bounds.entity.isin(previous.entity)].copy()
pool['rank']=pool.entity.map(lambda x:hashlib.sha256(('compaction42:'+x).encode()).hexdigest())
fresh=pool.sort_values('rank').head(2000).copy();fresh['split']='confirm'
chosen=pd.concat([previous[previous.split.ne('reserve')],fresh],ignore_index=True)
chosen.to_csv(run/'entities.csv',index=False)
fresh_ids=set(fresh.entity); events=[]
for row,line in lines():
 ids=set(BLOCK.findall(line))&fresh_ids
 if not ids:continue
 parts=line.split(' ',5)
 stamp=datetime.strptime(parts[0]+parts[1],'%y%m%d%H%M%S').replace(tzinfo=timezone.utc).timestamp()
 events.append({'row_id':row,'timestamp':stamp,'text':normalize(parts[5]),'blocks':sorted(ids),'hosts':sorted(set(IP.findall(parts[5])))})
print('fresh events',len(events),flush=True)
with (raw/'fresh_events.jsonl').open('w') as f:
 for e in events:f.write(json.dumps(e)+'\n')
oldframe=pd.read_json('data/temporal/snapshots.jsonl',lines=True)
frame=oldframe[oldframe.split.ne('reserve')].copy()
# Reuse exact previously constructed causal windows for historical splits.
source={e['row_id']:e for e in map(json.loads,Path('data/temporal/events.jsonl').read_text().splitlines())}
windows=[]
for row in frame.itertuples():
 windows.append([source[i] for i in row.evidence_ids])
totals=fresh.set_index('entity').events.to_dict();labels=fresh.set_index('entity').label.to_dict()
state={};new=[]
for raw_event in events:
 for block in raw_event['blocks']:
  hist,count,first=state.setdefault(block,(deque(maxlen=12),Counter(),raw_event['timestamp']))
  current=Event(raw_event['row_id'],raw_event['timestamp'],raw_event['text'],(('block',block),))
  token=event_token(current.text);repeat=count[token];count[token]+=1;seen=sum(count.values())
  stages=(['prefix10'] if seen==10 else [])+(['complete'] if seen==totals[block] else [])
  for stage in stages:
   prior=[Event(e['row_id'],e['timestamp'],e['text'],()) for e in hist]
   new.append({'entity':block,'row_id':current.row_id,'timestamp':current.timestamp,'seen':seen,'age':current.timestamp-first,'gap':current.timestamp-(hist[-1]['timestamp'] if hist else current.timestamp),'repeat_current':repeat,'unique_events':len(count),'line':current.text,'history':serialize(prior,current),'sequence':' '.join(event_token(e.text) for e in prior+[current]),'bag':' '.join(t for t,n in sorted(count.items()) for _ in range(n)),'evidence_ids':[e.row_id for e in prior]+[current.row_id],'label':labels[block],'split':'confirm','stage':stage})
   windows.append(list(hist)+[raw_event])
  hist.append(raw_event)
frame=pd.concat([frame,pd.DataFrame(new)],ignore_index=True)
frame['events']=windows
frame.to_json(raw/'base_snapshots.jsonl',orient='records',lines=True)
frame[['entity','row_id','timestamp','seen','split','stage','label','evidence_ids']].to_json(run/'snapshots.jsonl',orient='records',lines=True)
audit={'recorded_utc':datetime.now(timezone.utc).isoformat(),'fresh_eligible':len(pool),'confirmation':{'traces':len(fresh),'positives':int(fresh.label.sum()),'source_events':len(events)},'split_support':frame.groupby(['split','stage']).label.agg(['count','sum','mean']).reset_index().to_dict('records'),'excluded_previous_entities':len(previous),'new_entities_overlap_previous':len(set(fresh.entity)&set(previous.entity)),'wall_s':time.perf_counter()-start,'scope':'Additional traces in previously inspected final time regime, not new installation. Old test exploratory; confirmation row IDs previously unused.'}
(run/'data_audit.json').write_text(json.dumps(audit,indent=2))
paths=[run/'protocol.json',run/'entities.csv',run/'snapshots.jsonl',run/'data_audit.json',old/'entities.csv',old/'protocol.json',Path('data/temporal/HDFS_v1.zip'),Path('data/temporal/bounds.csv'),raw/'base_snapshots.jsonl']
(run/'data_registration.json').write_text(json.dumps({'recorded_utc':datetime.now(timezone.utc).isoformat(),'phase':'before all compaction fitting/features/model scoring','sha256':{str(p):sha(p) for p in paths}},indent=2))
print(json.dumps(audit),flush=True)
