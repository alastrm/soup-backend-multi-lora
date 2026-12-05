"""Rejected real-data row-ordering experiment, never shipped in the service ZIP.
Source preserved from research commit 89825ce; useful for reproducing the A/B.
"""
import math
from solution.native import NativeEngine


class StepMajorEngine(NativeEngine):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.adapter_major=True

    def select(self, names):
        sessions = sorted((self.sessions[n] for n in names), key=lambda s: (s.spec['tier'] != 'fast', s.sequence))
        candidates=[]
        for s in sessions:
            for position, index in enumerate(s.pending):
                candidates.append((s,index,position,len(s.rows[index]['input_ids'])))
        fast = [c for c in candidates if c[0].spec['tier']=='fast']
        forced = max(sessions,key=lambda s:s.wait_quanta) if not fast else None
        if forced is not None and forced.wait_quanta<3: forced=None
        anchors = ([fast[0][3]] if fast else [len(forced.rows[forced.pending[0]]['input_ids'])]
                   if forced else sorted({c[3] for c in candidates if c[2]==0}))
        best,best_score = [],-1
        for anchor in anchors:
            major=getattr(self,'adapter_major',False)
            def priority(c):
                prefix=(c[0] is not forced if forced else False,c[0].spec['tier']!='fast' if fast else False)
                if major:
                    first=len(c[0].rows[c[0].pending[0]]['input_ids'])
                    return prefix+(abs(math.log(max(1,first)/max(1,anchor))),c[0].sequence,c[2])
                return prefix+(c[2]!=0,abs(math.log(max(1,c[3])/max(1,anchor))),c[0].sequence,c[2])
            ordered=sorted(candidates,key=priority)
            selected=[]; length=0; real=0; fast_tokens=0
            deferred=[]
            for s,index,pos,size in ordered:
                if len(selected)>=self.max_rows: break
                if selected and max(size,anchor)/max(1,min(size,anchor))>1.6: continue
                alignment=getattr(self,'pad_multiple',1)
                proposed=math.ceil(max(length,size)/alignment)*alignment*(len(selected)+1)
                # A long/r64 row gets the conservative two-row T4 admission limit.
                max_rank=max([s.spec['lora']['r']]+[q.spec['lora']['r'] for q,_,_ in selected])
                limit=min(self.budget,2048) if max(length,size)>=768 and max_rank>=32 else self.budget
                if selected and proposed>limit: continue
                if fast and s.spec['tier']=='fast' and fast_tokens>=self.budget*.8:
                    deferred.append((s,index,pos,size)); continue
                selected.append((s,index,s.rows[index])); length=max(length,size); real+=size
                if s.spec['tier']=='fast': fast_tokens+=size
            # Return spare budget to fast if no compatible batch neighbour used it.
            for s,index,pos,size in deferred:
                max_rank=max([s.spec['lora']['r']]+[q.spec['lora']['r'] for q,_,_ in selected])
                limit=min(self.budget,2048) if max(length,size)>=768 and max_rank>=32 else self.budget
                if len(selected)<self.max_rows and math.ceil(max(length,size)/getattr(self,'pad_multiple',1))*getattr(self,'pad_multiple',1)*(len(selected)+1)<=limit:
                    selected.append((s,index,s.rows[index])); length=max(length,size); real+=size
            padded=max(1,math.ceil(length/getattr(self,'pad_multiple',1))*getattr(self,'pad_multiple',1)*len(selected))
            score=real*(real/padded)
            if score>best_score: best,best_score=selected,score
        return best

