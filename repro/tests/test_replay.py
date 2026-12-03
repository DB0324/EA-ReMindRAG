import numpy as np
from repro.core.memory_replay import update_edges, replay_edges

def test_memory_update_and_replay():
    g={'edges':[{'id':'e','embedding':[0.0]*768,'type':'relation','source':'a','target':'b'}]}
    q=np.zeros(768); q[0]=1
    update_edges(g,['e'],q,True)
    assert g['edges'][0]['embedding'][0] > 0
    assert replay_edges(g,q,threshold=0.0)[0]['id']=='e'
