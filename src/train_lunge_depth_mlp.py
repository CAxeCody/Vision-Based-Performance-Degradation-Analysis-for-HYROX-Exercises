"""Train a lunge-only semantic MLP from reviewed human feature labels.

Fixed epochs/primary seed. Splits must be assigned before fitting; no test tuning.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
from hyrox.semantic_mlp import train,SemanticMLP
from hyrox.exercises.sandbag_lunge_depth import FEATURES,FEATURE_VERSION,CLASSES,BINARY_CLASSES,MEANINGS,RED_LABEL_RULE
from hyrox.exports import write_json,write_table
from hyrox.pose import file_hash


def training_rows(rows,classes=CLASSES):
    usable,excluded,ids,anchors = [],[],set(),set()
    for original in rows:
        r = dict(original)
        sid = r['sample_id']
        anchor = (r['video_sha256'],int(r['bottom_frame']))
        if not sid or sid in ids or anchor in anchors:
            raise ValueError('Duplicate sample or video/bottom anchor')
        ids.add(sid);anchors.add(anchor)
        if r['feature_version']!=FEATURE_VERSION:
            raise ValueError('Lunge feature version mismatch')
        if r['label'] not in (*CLASSES,'','Unverified'):
            raise ValueError('Unknown human label')
        reason = ('partial_cycle' if r['complete']!='yes' else
                  'unusable_pose_features' if r['feature_status']!='usable' else
                  'no_decisive_human_label' if r['label'] not in CLASSES else None)
        if reason is None and r['label'] not in classes:reason='outside_declared_model_classes'
        if reason:
            excluded.append(dict(sample_id=sid,reason=reason))
            continue
        if r['view_reviewed'].strip().lower() not in {'true','yes','1'} or not r['reviewer'].strip() or not r['label_reason'].strip():
            raise ValueError('Human label requires view/subject review, reviewer and reason')
        if not r['source_group'].strip() or r['split'] not in {'train','validation','test'}:
            raise ValueError('Explicit source group and train/validation/test split required')
        x = np.asarray([float(r[k]) for k in FEATURES])
        if not np.isfinite(x).all():raise ValueError('Labeled training features must be finite')
        usable.append(r)
    if not usable:raise ValueError('No usable human depth labels: complete the label template first')
    for field in ('source_group','video_sha256','subject_id'):
        seen = {}
        for r in usable:
            group = r[field].strip()
            if not group:continue
            if group in seen and seen[group]!=r['split']:
                raise ValueError(f'{field} leakage across splits')
            seen[group] = r['split']
    if {r['split'] for r in usable}!={'train','validation','test'}:
        raise ValueError('Independent train, validation and test groups required')
    if len({r['source_group'] for r in usable if r['split']=='train'})<2:
        raise ValueError('At least two training source groups required')
    return usable,excluded


def classification_metrics(rows,classes=CLASSES):
    confusion = np.zeros((len(classes),len(classes)),dtype=int)
    for r in rows:confusion[classes.index(r['label']),classes.index(r['prediction'])] += 1
    recalls,f1s,per_class = [],[],{}
    for i,c in enumerate(classes):
        tp,n,p = int(confusion[i,i]),int(confusion[i].sum()),int(confusion[:,i].sum())
        recall = tp/n if n else None
        f1 = 2*tp/(n+p) if n+p else None
        per_class[c] = dict(reference_count=n,predicted_count=p,precision=tp/p if p else None,recall=recall,f1=f1)
        if n:recalls.append(recall);f1s.append(f1)
    return dict(samples=len(rows),accuracy=float(np.trace(confusion)/len(rows)) if rows else None,
        confusion_rows_truth_columns_prediction=confusion.tolist(),per_class=per_class,
        class_order=list(classes),all_classes_in_reference=len(recalls)==len(classes),
        balanced_accuracy_all_classes=float(np.mean(recalls)) if len(recalls)==len(classes) else None,
        macro_f1_all_classes=float(np.mean(f1s)) if len(f1s)==len(classes) else None)


def run(dataset,output,*,seed=5810,epochs=400,task='three_class'):
    if task not in ('three_class','yellow_green'):raise ValueError('Unknown model task')
    classes = CLASSES if task=='three_class' else BINARY_CLASSES
    dataset,output = Path(dataset),Path(output)
    with dataset.open(encoding='utf-8-sig',newline='') as stream:
        originals = list(csv.DictReader(stream))
    rows,excluded = training_rows(originals,classes)
    fitting = [r for r in rows if r['split']=='train']
    x = np.array([[float(r[k]) for k in FEATURES] for r in fitting])
    y = np.array([classes.index(r['label']) for r in fitting])
    weights,normalization,history = train(x,y,seed=seed,epochs=epochs,n_classes=len(classes))
    output.mkdir(parents=True,exist_ok=False)
    checkpoint = dict(format='numpy_semantic_mlp_v1',exercise='sandbag_lunge',feature_version=FEATURE_VERSION,
        architecture=[6,8,4,len(classes)],features=list(FEATURES),classes=list(classes),label_semantics=MEANINGS,
        task=task,red_label_rule=RED_LABEL_RULE,red_class_trained='red' in classes,
        normalization=normalization,weights=[w.tolist() for w in weights],seed=seed,epochs=epochs,
        recipe=dict(optimizer='full_batch_AdamW',lr=.005,weight_decay=.001,dropout=.1,
                    loss='inverse_class_frequency_weighted_CE',selection='fixed_final_epoch; no test-based model selection'),
        dataset_sha256=file_hash(dataset),parameters=sum(w.size for w in weights),
        training_source_groups=sorted({r['source_group'] for r in fitting}),
        subject_disjoint_verified=all(bool(r['subject_id'].strip()) for r in rows),
        limitation='Experimental projected depth only; scores uncalibrated; no rule certification')
    path = output/'lunge_depth_mlp.json'
    write_json(path,checkpoint)
    model = SemanticMLP(path,exercise='sandbag_lunge',features=FEATURES,classes=classes,meanings=MEANINGS,feature_version=FEATURE_VERSION)
    predictions = []
    for r in rows:
        features = np.asarray([float(r[k]) for k in FEATURES])
        prediction = model.predict(features)
        item = {k:r[k] for k in ('sample_id','video_sha256','source_group','subject_id','split','label')}
        item.update(prediction=prediction['color'])
        item.update({'score_'+c:prediction['scores'][c] for c in classes})
        predictions.append(item)
    metrics = {split:classification_metrics([r for r in predictions if r['split']==split],classes)
               for split in ('train','validation','test')}
    write_json(output/'metrics.json',metrics)
    write_table(output/'predictions.csv',predictions,tuple(predictions[0]))
    write_table(output/'training_history.csv',history,('epoch','training_balanced_ce'))
    write_table(output/'excluded_samples.csv',excluded,('sample_id','reason'))
    write_table(output/'labeled_dataset.csv',originals,tuple(originals[0]))
    write_json(output/'training_manifest.json',dict(checkpoint_sha256=file_hash(path),dataset_sha256=file_hash(dataset),
        seed=seed,epochs=epochs,excluded=len(excluded),normalization_fit='training_only',
        class_order=list(classes),red_class_trained='red' in classes,code_sha256={p.name:file_hash(p) for p in
            (Path(__file__),Path(__file__).parent/'hyrox/semantic_mlp.py',Path(__file__).parent/'hyrox/exercises/sandbag_lunge_depth.py')},
        warning='No subject-disjoint claim if subject IDs are missing. Split source groups must link all views/edits of one recording.'))
    return output


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=5810)
    parser.add_argument('--epochs',type=int,default=400)
    parser.add_argument('--task',choices=('three_class','yellow_green'),default='three_class')
    args = parser.parse_args()
    print(run(args.dataset,args.output,seed=args.seed,epochs=args.epochs,task=args.task))
