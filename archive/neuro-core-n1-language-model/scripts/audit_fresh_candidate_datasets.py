#!/usr/bin/env python3
"""Audit fresh v3 candidate corpora; never promotes synthetic rows."""
import argparse, json
from collections import Counter
from pathlib import Path
from validate_data import TASKS, validate_output

SYSTEM_PROMPT = "Ты NEURO CORE N1. Анализируй только переданную телеметрию. Выбирай только разрешённую задачу. Не выдумывай измерения. Верни один JSON n1.v1 без пояснений."
TRAIN_COUNTS = {"record_baseline":8,"inspect_low_activity_nodes":8,"test_safe_signal":7,"inspect_ecosystem_balance":7,"compare_forecast":7,"diagnose_runtime":7,"propose_recovery":7,"summarize_cycle":7}
EVAL_COUNTS = {task:25 for task in TASKS}
TRAIN_PROVENANCE = "freshly_authored_candidate_set_v3_2026-12-21"
EVAL_PROVENANCE = "fresh_independent_holdout_candidate_v2_2026-12-21"

def read_rows(path):
    rows=[]
    for n,line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(),1):
        if not line.strip(): continue
        try: row=json.loads(line)
        except json.JSONDecodeError as exc: raise ValueError(f"{path}:{n}: {exc}") from exc
        if not isinstance(row,dict): raise ValueError(f"{path}:{n}: row must be object")
        rows.append(row)
    return rows

def norm(value): return " ".join(value.split()).casefold()

def audit(train, evaluation):
    if len(train)!=58 or len(evaluation)!=200: raise ValueError(f"expected 58/200, got {len(train)}/{len(evaluation)}")
    tc,ec=Counter(),Counter()
    tp,ep=[],[]
    for i,row in enumerate(train,1):
        if row.get("synthetic") is not True or row.get("review_status")!="pending_review" or row.get("provenance")!=TRAIN_PROVENANCE:
            raise ValueError(f"train row {i}: provenance must remain synthetic/pending")
        msg=row.get("messages")
        if not isinstance(msg,list) or len(msg)!=3 or [m.get("role") for m in msg if isinstance(m,dict)]!=["system","user","assistant"]:
            raise ValueError(f"train row {i}: invalid messages")
        if any(not isinstance(m,dict) for m in msg) or msg[0].get("content")!=SYSTEM_PROMPT:
            raise ValueError(f"train row {i}: invalid system prompt")
        prompt=msg[1].get("content")
        if not isinstance(prompt,str) or not prompt.strip(): raise ValueError(f"train row {i}: empty prompt")
        validate_output(msg[2].get("content"))
        task=json.loads(msg[2]["content"])["task"]
        tc[task]+=1; tp.append(norm(prompt))
    if dict(tc)!=TRAIN_COUNTS: raise ValueError(f"train distribution mismatch: {dict(tc)}")
    if len(set(tp))!=len(tp): raise ValueError("duplicate train prompts")
    for i,row in enumerate(evaluation,1):
        if row.get("synthetic") is not True or row.get("review_status")!="pending_review" or row.get("provenance")!=EVAL_PROVENANCE:
            raise ValueError(f"eval row {i}: provenance must remain synthetic/pending")
        prompt,task,forbidden=row.get("input"),row.get("must_task"),row.get("must_not")
        if not isinstance(prompt,str) or not prompt.strip() or task not in TASKS: raise ValueError(f"eval row {i}: invalid input/task")
        if not isinstance(forbidden,list) or len(forbidden)!=7 or len(set(forbidden))!=7 or set(forbidden)!=TASKS-{task}:
            raise ValueError(f"eval row {i}: must_not must contain exactly the other seven tasks")
        if not isinstance(row.get("case_id"),str) or not row["case_id"].strip(): raise ValueError(f"eval row {i}: missing case_id")
        ec[task]+=1; ep.append(norm(prompt))
    if dict(ec)!=EVAL_COUNTS: raise ValueError(f"eval distribution mismatch: {dict(ec)}")
    if len(set(ep))!=len(ep): raise ValueError("duplicate eval prompts")
    overlap=set(tp)&set(ep)
    if overlap: raise ValueError(f"train/eval overlap: {len(overlap)}")
    return {"train":len(train),"evaluation":len(evaluation),"train_class_counts":dict(tc),"eval_class_counts":dict(ec),"train_duplicates":0,"eval_duplicates":0,"train_eval_overlap":0,"provenance":"synthetic_pending_review","training_eligible":False,"quality_claim_eligible":False}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",default="data/recreated_candidates/train_recreated_pending_v3.jsonl")
    p.add_argument("--eval",dest="evaluation",default="data/recreated_candidates/eval_recreated_pending_v2.jsonl")
    a=p.parse_args()
    print(json.dumps(audit(read_rows(a.train),read_rows(a.evaluation)),ensure_ascii=False,indent=2))
if __name__=="__main__": main()
