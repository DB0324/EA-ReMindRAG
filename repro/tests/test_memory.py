import numpy as np
from repro.state import positive_update, negative_update
def test_updates_finite_and_directional():
    v=np.zeros(3); u=np.array([1.,0.,0.]); assert positive_update(v,u)[0] > 0
    before=np.array([.5,.2,.1]); after=negative_update(before,u)
    assert np.isfinite(after).all() and after[0] < before[0]

