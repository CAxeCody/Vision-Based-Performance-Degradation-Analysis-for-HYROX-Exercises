"""Optional lunge depth inference and descriptive within-clip temporal changes."""
import math
import json
import numpy as np
from ..semantic_mlp import SemanticMLP
from .sandbag_lunge_depth import FEATURES,CLASSES,BINARY_CLASSES,MEANINGS,FEATURE_VERSION,frame_proxies,depth_features

VERSION = 'sandbag_lunge_assessment_v1'


def load_model(path):
    from pathlib import Path
    classes = tuple(json.loads(Path(path).read_text(encoding='utf-8')).get('classes',[]))
    if classes not in (CLASSES,BINARY_CLASSES):raise ValueError('Unsupported lunge class scope')
    return SemanticMLP(path,exercise='sandbag_lunge',features=FEATURES,classes=classes,
                       meanings=MEANINGS,feature_version=FEATURE_VERSION)


def assess(pose,analysis,*,model=None,view_reviewed=False):
    if analysis.pose_variant!='raw' or analysis.video_id!=pose.metadata['source_sha256'][:16]:
        raise ValueError('Raw analysis/video identity required')
    extras = next(t.rows for t in analysis.exercise_result.supplements
                  if t.filename=='sandbag_lunge_repetitions.csv')
    by_id = {r['rep_id']:r for r in extras}
    if len(by_id)!=len(extras) or set(by_id)!={r['rep_id'] for r in analysis.repetitions}:
        raise ValueError('Lunge supplement joins do not match repetitions')
    proxies = frame_proxies(pose,analysis.options.min_visibility)
    rows,temporal,previous_end = [],[],0
    for rep in analysis.repetitions:
        extra = by_id[rep['rep_id']]
        start,end,bottom = rep['start_frame'],rep['end_frame'],extra['bottom_frame']
        if not previous_end<=start<bottom<extra['extension_frame']<end<=len(pose.landmarks):
            raise ValueError('Invalid lunge interval/event order')
        previous_end = end
        x,quality = depth_features(proxies,bottom,len(pose.landmarks),pose.metadata['fps'])
        prediction,reason = None,quality['reason']
        if x is not None:
            if not view_reviewed:reason = 'subject_and_view_not_reviewed'
            elif model is None:reason = 'no_lunge_checkpoint'
            else:
                prediction = model.predict(x)
                reason = 'experimental_projected_depth_mlp; not knee-ground contact or full validity'
                if getattr(model,'classes',CLASSES)==BINARY_CLASSES:
                    reason = 'yellow_green_only; red_not_trained; projected_depth_not_contact_verification'
        row = {k:rep[k] for k in ('schema_version','run_id','video_id','exercise','rep_id','start_frame','end_frame')}
        row.update(bottom_frame=bottom,bottom_s=bottom/pose.metadata['fps'],depth_color=prediction['color'] if prediction else 'Unverified',
            depth_source='mlp' if prediction else 'unavailable',depth_feature_side=quality['side'],
            depth_feature_coverage=quality['coverage'],depth_score_margin=prediction['margin'] if prediction else None,
            model_sha256=getattr(model,'sha256',None),overall_validity='unverified',view_reviewed=int(view_reviewed),reason=reason)
        for color in CLASSES:row['depth_score_'+color] = prediction['scores'].get(color) if prediction else None
        row.update({name:float(x[i]) if x is not None else None for i,name in enumerate(FEATURES)})
        rows.append(row)
        valid = extra['feature_reliability']=='OK'
        # Same-side references: a rear-leg ROM need not equal a front-leg ROM.
        side = extra['leading_leg']
        timed = {k:rep[k] for k in ('run_id','video_id','exercise','rep_id')}
        timed.update(bottom_s=row['bottom_s'],leading_leg=side,duration_s=rep['duration_s'],
            descent_s=extra['descent_s'],ascent_s=extra['ascent_s'],
            ascent_descent_ratio=extra['ascent_s']/extra['descent_s'],
            previous_detected_bottom_interval_s=(row['bottom_s']-rows[-2]['bottom_s']) if len(rows)>1 else None,
            feature_reliability=extra['feature_reliability'],eligible_for_trend=int(valid and side!='unknown'))
        for name in ('left_knee_rom_deg','right_knee_rom_deg','left_max_torso_lean_deg','right_max_torso_lean_deg'):
            timed[name] = extra[name]
        temporal.append(timed)
    trends = []
    for side in ('left','right'):
        usable = [r for r in temporal if r['leading_leg']==side and r['eligible_for_trend']]
        result = dict(leading_leg=side,usable_repetitions=len(usable),status='insufficient_same_side_repetitions',
                      minimum_repetitions=6,interpretation='descriptive movement change only; no physiological fatigue label')
        if len(usable)>=6:
            result['status'] = 'descriptive_comparison_available'
            for name in ('duration_s','ascent_s','ascent_descent_ratio',f'{side}_knee_rom_deg',f'{side}_max_torso_lean_deg'):
                early = [r[name] for r in usable[:3]]
                late = [r[name] for r in usable[-3:]]
                if np.isfinite(early+late).all():
                    a,b = float(np.median(early)),float(np.median(late))
                    result[name] = dict(early_three_median=a,late_three_median=b,absolute_change=b-a,
                                        relative_change=(b-a)/abs(a) if abs(a)>1e-8 else None)
        trends.append(result)
    return rows,proxies,temporal,trends
