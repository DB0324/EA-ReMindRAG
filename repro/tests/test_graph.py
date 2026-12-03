import numpy as np
from repro.core.embeddings import EmbeddingModel
from repro.core.graph_builder import build_graph
from repro.core.traversal import GraphRetriever

def test_graph_has_paper_structure_and_zero_memory():
    row={'_id':'x','context':[['Title',['Alice founded Acme.','Acme is in Paris.']]]}
    g=build_graph(row,EmbeddingModel())
    assert g['dimension']==768 and g['chunks']
    assert any(n['type']=='anchor' for n in g['nodes'])
    assert any(e['type']=='connection' for e in g['edges'])
    assert any(e['type']=='relation' for e in g['edges'])
    assert all(np.linalg.norm(e['embedding'])==0 for e in g['edges'])

def test_retrieval_returns_chunks():
    row={'_id':'x','context':[['Title',['Alice founded Acme.','Acme is in Paris.']]]}
    g=build_graph(row,EmbeddingModel())
    result=GraphRetriever(g,EmbeddingModel(),max_hops=4).retrieve('Where is Acme?')
    assert result['chunks']
