"""Select a unique cohort from the restored training index."""
import argparse
import json
import math
import sqlite3
from pathlib import Path

import numpy as np
from engine.data import HERE, manifest_rows, ordered_training_rows

def select_label_aware(features, pool_support, goals, size):
    """Same chunked greedy cover and stable fill as the original E1 selector."""
    chosen=np.zeros(len(features),dtype=bool)
    support=np.zeros(features.shape[1],dtype=np.float32)
    while np.any(support<goals) and chosen.sum()<size:
        deficit=np.maximum(goals-support,0)
        weights=(deficit/np.maximum(goals,1))/np.sqrt(np.maximum(pool_support,1))
        scores=features@weights
        scores[chosen]=-1
        order=np.argsort(-scores,kind='stable')
        eligible=order[scores[order]>0][:min(32,size-int(chosen.sum()))]
        if not len(eligible):
            break
        chosen[eligible]=True
        support+=features[eligible].sum(0)
    count=int(chosen.sum())
    for i in range(len(features)):
        if count==size:
            break
        if not chosen[i]:
            chosen[i]=True
            count+=1
    result=np.flatnonzero(chosen)
    assert len(result)==size and np.all(features[result].sum(0)>=goals), 'Label quotas infeasible'
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--size',type=int, default=10000)
    parser.add_argument('--seed',type=int, default=42)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    pool = HERE/'expansion50k/combined_valid_train_150k.jsonl'
    rows = ordered_training_rows(manifest_rows(pool),args.seed)
    if not 1 <= args.size <= len(rows):
        raise ValueError('Cohort size outside pool')
    ids = {r['id']:i for i,r in enumerate(rows)}
    database = HERE/'expansion50k/index_150k_18classes.sqlite'
    with sqlite3.connect(f'file:{database}?mode=ro',uri=True) as db:
        classes = [r[0] for r in db.execute('SELECT class_id FROM classes ORDER BY position')]
        positions = {c:j for j,c in enumerate(classes)}
        features = np.zeros((len(rows),2*len(classes)),dtype=np.float32)
        for key,c,y in db.execute("SELECT id,class_id,value FROM labels WHERE split='train'"):
            features[ids[key],positions[c]+(1-y)*len(classes)] = 1
    support = features.sum(0)
    floor = [math.ceil(v*args.size/10000) for v in [350]*18+[250]*18]
    goals = np.minimum(support,np.maximum(features[:args.size].sum(0),floor))
    indices = select_label_aware(features,support,goals,args.size)
    with args.output.open('x') as f:
        for i in indices:
            f.write(json.dumps(rows[i],separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
