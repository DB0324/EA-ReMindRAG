import re, string

def normalize(s):
    s=str(s or '').lower(); s=re.sub(r'\b(a|an|the)\b',' ',s); s=''.join(ch for ch in s if ch not in string.punctuation); return ' '.join(s.split())
def em(pred,gold): return float(normalize(pred)==normalize(gold))
def f1(pred,gold):
    p,g=normalize(pred).split(),normalize(gold).split()
    if not p or not g: return float(p==g)
    common=sum(min(p.count(x),g.count(x)) for x in set(p)&set(g))
    return 2*common/(len(p)+len(g)) if common else 0.0
