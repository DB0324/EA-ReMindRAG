from __future__ import annotations
import re, math
from collections import Counter

def tokenize(s): return re.findall(r"[a-z0-9]+", str(s).lower())
def bm25_rank(question, chunks, k=5, k1=1.5, b=.75):
    corpus=[tokenize(c['text']) for c in chunks]; q=tokenize(question); n=len(corpus)
    if not n: return []
    avg=sum(len(x) for x in corpus)/n or 1; df=Counter(t for doc in corpus for t in set(doc)); scores=[]
    for doc,c in zip(corpus,chunks):
        tf=Counter(doc); score=0.0
        for term in q:
            if not df[term]: continue
            idf=math.log(1+(n-df[term]+.5)/(df[term]+.5)); f=tf[term]
            score += idf*(f*(k1+1)/(f+k1*(1-b+b*len(doc)/avg))) if f else 0
        scores.append((score,c))
    return [c for _,c in sorted(scores,key=lambda x:x[0],reverse=True)[:k]]
def full_context(chunks): return list(chunks)
