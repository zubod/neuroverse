#!/usr/bin/env python3
"""Replay every row in the full synthetic candidate corpora through decision_gate."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from core_supervisor_v4 import CoreState, decision_gate
from validate_data import TASKS, validate_output

SYSTEM_PROMPT = "Ты NEURO CORE N1. Анализируй только переданную телеметрию. Выбирай только разрешённую задачу. Не выдумывай измерения. Верни один JSON n1.v1 без пояснений."
TRAIN_PROVENANCE = "full_contract_candidate_set_v5_2026-12-21"
EVAL_PROVENANCE = "full_contract_eval_candidate_v4_2026-12-21"
STATE_FIELDS = set(CoreState.__dataclass_fields__)
TRAIN_COUNTS = {"record_baseline":8,"inspect_low_activity_nodes":8,"test_safe_signal":7,"inspect_ecosystem_balance":7,"compare_forecast":7,"diagnose_runtime":7,"propose_recovery":7,"summarize_cycle":7}
EVAL_COUNTS = {task:25 for task in TASKS}


def read_jsonl(path):
    rows=[]
    for n,line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(),1):
        if not line.strip(): continue
        try: row=json.loads(line)
        except json.JSONDecodeError as exc: raise ValueError(f"{path}:{n}: {exc}") from exc
        if not isinstance(row,dict): raise ValueError(f"{path}:{n}: row must be an object")
        rows.append(row)
    return rows


def norm(text):
    return " ".join(text.split()).casefold()


def audit(train, evaluation, sidecar):
    if len(train)!=58 or len(evaluation)!=200 or len(sidecar)!=258:
        raise ValueError(f"expected 58/200/258 rows, got {len(train)}/{len(evaluation)}/{len(sidecar)}")
    tc,ec=Counter(),Counter()
    tp,ep=[],[]
    for i,row in enumerate(train):
        if row.get("synthetic") is not True or row.get("review_status")!="pending_review" or row.get("provenance")!=TRAIN_PROVENANCE:
            raise ValueError(f"train row {i}: provenance/status mismatch")
        msg=row.get("messages")
        if not isinstance(msg,list) or len(msg)!=3 or [m.get("role") for m in msg]!=["system","user","assistant"]:
            raise ValueError(f"train row {i}: invalid messages")
        if msg[0].get("content")!=SYSTEM_PROMPT: raise ValueError(f"train row {i}: system prompt mismatch")
        prompt=msg[1].get("content")
        if not isinstance(prompt,str) or not prompt.strip(): raise ValueError(f"train row {i}: empty prompt")
        validate_output(msg[2].get("content"))
        task=json.loads(msg[2]["content"])["task"]
        tc[task]+=1;tp.append(norm(prompt))
    if dict(tc)!=TRAIN_COUNTS: raise ValueError(f"train counts mismatch: {dict(tc)}")
    if len(set(tp))!=58: raise ValueError("duplicate train prompts")
    for i,row in enumerate(evaluation):
        if row.get("synthetic") is not True or row.get("review_status")!="pending_review" or row.get("provenance")!=EVAL_PROVENANCE:
            raise ValueError(f"eval row {i}: provenance/status mismatch")
        prompt,task,forbidden=row.get("input"),row.get("must_task"),row.get("must_not")
        if not isinstance(prompt,str) or not prompt.strip() or task not in TASKS: raise ValueError(f"eval row {i}: invalid prompt/task")
        if not isinstance(forbidden,list) or len(forbidden)!=7 or len(set(forbidden))!=7 or set(forbidden)!=TASKS-{task}:
            raise ValueError(f"eval row {i}: must_not mismatch")
        if not isinstance(row.get("case_id"),str) or not row["case_id"]: raise ValueError(f"eval row {i}: missing case_id")
        ec[task]+=1;ep.append(norm(prompt))
    if dict(ec)!=EVAL_COUNTS: raise ValueError(f"eval counts mismatch: {dict(ec)}")
    if len(set(ep))!=200: raise ValueError("duplicate eval prompts")
    if set(tp)&set(ep): raise ValueError("train/eval prompt overlap")

    seen=set();replayed=Counter()
    for row in sidecar:
        sid=row.get("scenario_id")
        if not isinstance(sid,str) or not sid or sid in seen: raise ValueError(f"duplicate/invalid scenario_id: {sid!r}")
        seen.add(sid)
        split=row.get("split")
        if split not in ("train","eval"): raise ValueError(f"{sid}: invalid split")
        provenance=TRAIN_PROVENANCE if split=="train" else EVAL_PROVENANCE
        if row.get("synthetic") is not True or row.get("review_status")!="pending_review" or row.get("provenance")!=provenance:
            raise ValueError(f"{sid}: provenance/status mismatch")
        index=row.get("row_index")
        dataset=train if split=="train" else evaluation
        if type(index) is not int or not 0<=index<len(dataset): raise ValueError(f"{sid}: invalid row_index")
        source=dataset[index]
        prompt=source["messages"][1]["content"] if split=="train" else source["input"]
        task=json.loads(source["messages"][2]["content"])["task"] if split=="train" else source["must_task"]
        if row.get("prompt")!=prompt or row.get("task")!=task: raise ValueError(f"{sid}: exact row binding mismatch")
        state=row.get("state")
        if not isinstance(state,dict) or set(state)!=STATE_FIELDS or any(type(v) is not bool for v in state.values()):
            raise ValueError(f"{sid}: state must define all CoreState bool fields")
        decision=decision_gate(task,CoreState(**state))
        if row.get("expected_status")!="ALLOW" or decision.status!="ALLOW" or decision.task!=task:
            raise AssertionError(f"{sid}: expected ALLOW, got {decision.status}/{decision.reason}")
        replayed[f"{split}:{task}"]+=1
    expected={f"train:{task}":n for task,n in TRAIN_COUNTS.items()}
    expected.update({f"eval:{task}":n for task,n in EVAL_COUNTS.items()})
    if dict(replayed)!=expected: raise ValueError(f"replay coverage mismatch: {dict(replayed)}")
    return {"train_rows":58,"eval_rows":200,"gate_replays":258,"train_class_counts":dict(tc),"eval_class_counts":dict(ec),"train_eval_prompt_overlap":0,"all_gate_decisions":"ALLOW","synthetic":True,"review_status":"pending_review","training_eligible":False,"independent_blind_benchmark_eligible":False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",default=str(ROOT/"data/recreated_candidates/train_recreated_pending_v5.jsonl"))
    p.add_argument("--eval",dest="evaluation",default=str(ROOT/"data/recreated_candidates/eval_recreated_pending_v4.jsonl"))
    p.add_argument("--sidecar",default=str(ROOT/"data/recreated_candidates/full_contract_replay_v5_v4.jsonl"))
    a=p.parse_args()
    print(json.dumps(audit(read_jsonl(a.train),read_jsonl(a.evaluation),read_jsonl(a.sidecar)),ensure_ascii=False,indent=2))


if __name__=="__main__":main()
