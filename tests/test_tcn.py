"""TCN contract, side permutation, leakage and context tests; no test-set tuning."""
from dataclasses import replace
import numpy as np
import pytest
torch=pytest.importorskip('torch')
from hyrox.refinement.tcn import (TemporalRefiner,canonical,map_plan,fit_normalizer,pack,
                                 context_bounds,windows,hidden_loss,SWAP)
from hyrox.refinement.experiment import synthetic_sequence
from hyrox.refinement.masking import make_plan,apply_mask


def test_side_permutation_preserves_physical_hidden_points():
    s=synthetic_sequence(0,0);plan=make_plan(s,20,'leg',start=30)
    old,h=apply_mask(s,plan);new,h2=apply_mask(canonical(s),map_plan(plan))
    np.testing.assert_equal(new.xy,old.xy[:,SWAP])
    np.testing.assert_equal(h2,h[:,SWAP])
    np.testing.assert_equal(canonical(canonical(s)).xy,s.xy)


def test_normalizer_uses_train_only():
    s=synthetic_sequence(0,0);v=synthetic_sequence(1,0)
    a=fit_normalizer([(s,s,'train'),(v,v,'val')])
    bad=replace(v,xy=v.xy+100000)
    b=fit_normalizer([(s,s,'train'),(bad,bad,'val')])
    assert a==b


def test_pack_does_not_read_hidden_truth_into_input():
    s=synthetic_sequence(0,0);norm=fit_normalizer([(s,s,'train')])
    _,hidden=apply_mask(s,make_plan(s,20,'leg',start=20))
    changed=s.xy.copy();changed[hidden]+=500
    x,y,h,o=pack(s,0,63,hidden,norm)
    x2,y2,_,_=pack(replace(s,xy=changed),0,63,hidden,norm)
    assert torch.equal(x,x2) and not torch.equal(y,y2)
    assert not x[h][:,:2].any() and not o[h].any()


def test_short_clip_padding_has_no_supervision_or_observation():
    s=synthetic_sequence(0,0);norm=fit_normalizer([(s,s,'train')]);h=np.zeros(s.observed.shape,bool)
    h[10:15,2]=True;x,y,hidden,o=pack(s,0,25,h,norm)
    assert x.shape==(63,8,5) and not x[25:].any() and not hidden[25:].any() and not o[25:].any()


@pytest.mark.parametrize('start',[1,30,219])
def test_same_context_includes_both_gap_endpoints(start):
    s=synthetic_sequence(0,0);p=make_plan(s,20,'leg',start=start)
    a,b=context_bounds(s,p)
    assert b-a==63 and a<=p.start-1 and p.stop<b


def test_model_shape_loss_and_gradients():
    torch.set_num_threads(2);model=TemporalRefiner()
    x=torch.randn(2,63,8,5);y=model(x)
    assert y.shape==(2,63,8,2)
    h=torch.zeros((2,63,8),dtype=torch.bool);h[:,20:40,2]=True
    loss=hidden_loss(y,torch.zeros_like(y),h,~h);loss.backward()
    assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_windows_overlap_without_crossing_clip_and_cover_tail():
    s=synthetic_sequence(0,0);ws=windows(s)
    assert all(0<=a<b<=len(s.xy) and b-a==63 for a,b in ws)
    assert ws[-1][1]==len(s.xy) and ws[1][0]==4
