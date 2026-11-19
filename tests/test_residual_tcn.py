"""Residual input isolation, identity initialization, endpoint policy and provenance."""
from dataclasses import replace
import numpy as np
import pytest
torch=pytest.importorskip('torch')
from hyrox.refinement.experiment import synthetic_sequence
from hyrox.refinement.masking import make_plan,apply_mask
from hyrox.refinement.tcn import fit_normalizer
from hyrox.refinement.residual_tcn import (ResidualTCN,pack_input,loss_target,masked_loss,
    combine,cut_sequence,augment_pair)
from hyrox.refinement.direct_diagnostics import spatial_diagnostic,lag_diagnostic


def sample(start=20,length=20):
    source=synthetic_sequence(0,0);target=cut_sequence(source,0,63)
    corrupted,h=apply_mask(target,make_plan(target,length,'leg',start=start,interior=False))
    norm=fit_normalizer([(source,source,'train')])
    return target,corrupted,h,norm


def test_initial_residual_is_exactly_linear_in_pixels():
    target,source,h,norm=sample();packed=pack_input(source,norm);model=ResidualTCN()
    delta=model(packed.x[None])[0].detach().numpy()
    assert np.count_nonzero(delta)==0
    output,provenance=combine(packed,delta)
    np.testing.assert_equal(output.xy,packed.linear.xy)
    assert (provenance[h]==2).all() and not output.corrected.any()


def test_observed_points_visibility_and_raw_inputs_never_change():
    target,source,h,norm=sample();snapshot=source.xy.copy();vis=source.visibility.copy()
    packed=pack_input(source,norm);output,prov=combine(packed,np.ones((63,8,2)),.5)
    np.testing.assert_equal(output.xy[source.observed],source.xy[source.observed])
    np.testing.assert_equal(source.xy,snapshot);np.testing.assert_equal(source.visibility,vis)
    assert not output.corrected.any() and (prov[h]==3).all() and np.isnan(output.prediction_confidence).all()


def test_changed_hidden_truth_cannot_change_input_or_linear_estimate():
    target,source,h,norm=sample();first=pack_input(source,norm)
    xy=target.xy.copy();xy[h]+=1000;changed=replace(target,xy=xy)
    source2,_=apply_mask(changed,make_plan(changed,20,'leg',start=20))
    second=pack_input(source2,norm)
    assert torch.equal(first.x,second.x)
    np.testing.assert_equal(first.linear.xy,second.linear.xy)
    y,v=loss_target(first,target,h);y2,_=loss_target(second,changed,h)
    assert not torch.equal(y,y2) and v.any()


@pytest.mark.parametrize('start',[0,43])
def test_edge_gaps_remain_unavailable_and_unsupervised(start):
    target,source,h,norm=sample(start=start);packed=pack_input(source,norm)
    output,prov=combine(packed,np.ones((63,8,2)))
    assert np.isnan(output.xy[h]).all() and (prov[h]==0).all()
    assert packed.unsupported[h].all()
    _,valid=loss_target(packed,target,h);assert not valid.any()


def test_short_padding_not_a_missing_observation_or_target():
    target,source,h,norm=sample(start=5,length=5)
    source=cut_sequence(source,0,25);target=cut_sequence(target,0,25);h=h[:25]
    p=pack_input(source,norm);y,v=loss_target(p,target,h)
    assert p.x.shape==(63,8,9) and not p.x[25:].any() and not v[25:].any() and not y[25:].any()


def test_zero_scaling_is_exact_baseline_even_with_nonzero_delta():
    _,source,_,norm=sample();p=pack_input(source,norm)
    output,prov=combine(p,np.full((63,8,2),100.),0.)
    np.testing.assert_equal(output.xy,p.linear.xy);assert not (prov==3).any()


def test_valid_loss_excludes_natural_missing_and_observed_labels():
    target,source,h,norm=sample();p=pack_input(source,norm);y,v=loss_target(p,target,h)
    prediction=torch.zeros_like(y,requires_grad=True);loss=masked_loss(prediction,y,v);loss.backward()
    assert not prediction.grad[~v].any() and torch.isfinite(prediction.grad).all()


def test_affine_and_mirror_augmentation_preserves_endpoint_only_interpolation():
    target,source,h,norm=sample();p=pack_input(source,norm)
    aug=dict(flip=True,scale=1.1,translation=np.array([.02,-.03]))
    s2,t2,h2=augment_pair(source,target,h,aug);p2=pack_input(s2,norm)
    raw_linear=replace(source,xy=p.linear.xy,observed=p.linear.available)
    transformed,_,_=augment_pair(raw_linear,target,h,aug)
    np.testing.assert_allclose(p2.linear.xy,transformed.xy,atol=1e-10,equal_nan=True)
    assert not s2.observed[h2].any()


def test_oracle_diagnostics_detect_known_scale_translation():
    rng=np.random.default_rng(1);target=rng.normal(size=(20,8,2));prediction=target*2+[10,-3]
    valid=np.ones((20,8),bool);hidden=valid.copy()
    r=spatial_diagnostic(prediction,target,valid,hidden)
    assert r['oracle_scale']==pytest.approx(.5)
    assert r['oracle_scale_translation_hidden_jpe_px']<1e-12


def test_lag_diagnostic_known_shift_uses_common_cohort():
    t=np.arange(40.)[:,None,None];target=np.concatenate([np.sin(t*.3),np.cos(t*.2)],axis=2)
    prediction=np.concatenate([np.sin((t+2)*.3),np.cos((t+2)*.2)],axis=2)
    r=lag_diagnostic(prediction,target,np.ones((40,1),bool))
    assert r['best_lag_frames']==2 and r['best_centered_jpe_px']<1e-12
