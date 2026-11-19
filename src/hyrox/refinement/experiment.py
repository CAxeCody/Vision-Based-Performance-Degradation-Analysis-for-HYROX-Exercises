"""Small, auditable baseline runner. No inference, smoothing, training or downloads."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import uuid
import numpy as np
from ..exports import write_json, write_table
from ..pose import file_hash
from .data import PoseSequence, save_sequence, load_sequence, assert_aligned, validate_splits
from .masking import MaskPlan, make_plan, apply_mask, PATTERNS
from .baselines import recover
from .evaluation import evaluate, aggregate, evaluate_events


def synthetic_sequence(athlete,view):
    """Procedural 2D curves ONLY; not a physics simulation or calibrated multiview."""
    n,fps,width,height=240,30.,640,480
    time=np.arange(n)/fps
    q=(1-np.cos(2*np.pi*(time/2.1+athlete*.035)))/2
    xy=np.empty((n,8,2))
    for side in range(2):
        offset=side*4
        hip_x=width*(.48+side*.035+.012*np.sin(2*np.pi*time/2.1))
        hip_y=height*(.43+(.14+athlete*.002)*q)
        xy[:,offset+1]=np.stack([hip_x,hip_y],axis=-1)
        xy[:,offset]=np.stack([hip_x-width*.06*q,hip_y-height*.23],axis=-1)
        xy[:,offset+2]=np.stack([hip_x+width*(.02+.08*q),hip_y+height*.16],axis=-1)
        xy[:,offset+3]=np.stack([np.full(n,width*(.47+side*.035)),np.full(n,height*.91)],axis=-1)
    if view:
        xy[...,0]=(xy[...,0]-width/2)*.78+width/2
    meta=dict(dataset="SYNTHETIC_pose8_demo",video_id=f"SYNTHETIC_actor{athlete}_view{view}",
        athlete_id=f"SYNTHETIC_actor{athlete}",action="SYNTHETIC_squat_like",
        recording_id=f"SYNTHETIC_capture_actor{athlete}",view_id=f"SYNTHETIC_view{view}",
        source_type="synthetic_annotation",is_synthetic=True,width=width,height=height,fps=fps,
        generator="Procedural 2D curves, not real RGB, MoCap, or calibrated projection")
    return PoseSequence(xy,np.ones((n,8)),np.ones((n,8),dtype=bool),time,meta)


def create_synthetic_dataset(output):
    folder=output/"synthetic_data"
    folder.mkdir()
    pairs=[]
    manifest=[]
    for athlete in range(6):
        split="train" if athlete<3 else "val" if athlete==3 else "test"
        for view in range(2):
            sequence=synthetic_sequence(athlete,view)
            name=f"actor{athlete}_view{view}.npz"
            save_sequence(folder/name,sequence)
            pairs.append((sequence,sequence,split))
            manifest.append(dict(input=f"synthetic_data/{name}",target=f"synthetic_data/{name}",split=split))
    write_json(output/"dataset_manifest.json",dict(schema_version="pose8_pairs.v1",pairs=manifest))
    return pairs


def load_pairs(manifest_path):
    manifest_path=Path(manifest_path)
    data=json.loads(manifest_path.read_text(encoding="utf-8"))
    if data.get("schema_version")!="pose8_pairs.v1" or not data.get("pairs"):
        raise ValueError("Expected nonempty pose8_pairs.v1 manifest")
    pairs=[]
    for entry in data["pairs"]:
        source=load_sequence(manifest_path.parent/entry["input"])
        target=load_sequence(manifest_path.parent/entry["target"])
        assert_aligned(source,target)
        if target.metadata["source_type"] not in {"ground_truth","synthetic_annotation"}:
            raise ValueError("Targets must be independent annotations, not pose-model predictions")
        pairs.append((source,target,entry["split"]))
    validate_splits([(seq,split) for source,target,split in pairs for seq in (source,target)])
    keys=[source.key for source,_,_ in pairs]
    if len(keys)!=len(set(keys)):
        raise ValueError("Duplicate sequence pair in manifest")
    return pairs


def run_experiment(output,pairs,*,seed=5810,fixed_plans=None,max_gap_s=.15,bounded_max_gap_frames=None):
    if bounded_max_gap_frames is not None and (type(bounded_max_gap_frames) is not int or bounded_max_gap_frames<0):
        raise ValueError('Bounded frame limit must be a nonnegative integer')
    validate_splits([(seq,split) for source,target,split in pairs for seq in (source,target)])
    tests=[(source,target) for source,target,split in pairs if split=="test"]
    if not tests:
        raise ValueError("Manifest needs a held-out test split")
    if len({s.key for s,_,_ in pairs})!=len(pairs):
        raise ValueError("Duplicate sequence pair")
    for source,target in tests:
        assert_aligned(source,target)
    if fixed_plans is None:
        plans=[make_plan(target,length,pattern,side,seed) for _,target in tests
               for length in (5,10,20) for pattern in PATTERNS for side in ("left","right")]
    else:
        plans=list(fixed_plans)
    if not plans:
        raise ValueError("No mask plans")
    lookup={source.key:(source,target) for source,target in tests}
    rows=[]
    predictions={}
    masked_inputs={}
    for case,plan in enumerate(plans):
        if tuple(plan.sequence_key) not in lookup:
            raise ValueError("Fixed plan references an unknown or non-test sequence")
        source,target=lookup[tuple(plan.sequence_key)]
        corrupted,hidden=apply_mask(source,plan)
        case_id=f"case_{case:04d}"
        masked_inputs[case_id+"_xy"]=corrupted.xy
        masked_inputs[case_id+"_observed"]=corrupted.observed
        masked_inputs[case_id+"_raw_visibility"]=corrupted.visibility
        masked_inputs[case_id+"_hidden"]=hidden
        for method in ("raw","linear","bounded"):
            limit=max_gap_s if bounded_max_gap_frames is None else bounded_max_gap_frames/source.metadata['fps']
            result=recover(corrupted,method,max_gap_s=limit)
            row=dict(case_id=case_id,dataset=source.metadata["dataset"],video_id=source.metadata["video_id"],
                athlete_id=source.metadata["athlete_id"],recording_id=source.metadata["recording_id"],
                action=source.metadata["action"],view_id=source.metadata["view_id"],is_synthetic=source.metadata["is_synthetic"],
                input_source=source.metadata["source_type"],target_source=target.metadata["source_type"],
                pattern=plan.pattern,side=plan.side,gap_frames=plan.length,
                gap_seconds=None if source.metadata.get('timebase')=='frame_index' else plan.length/source.metadata["fps"],
                start_frame=plan.start,end_frame=plan.stop,method=method,**evaluate(result,target,hidden))
            rows.append(row)
            prefix=case_id+"_"+method
            for name in ("xy","available","imputed","corrected","prediction_confidence"):
                predictions[prefix+"_"+name]=getattr(result,name)
    write_table(output/"metrics.csv",rows,tuple(rows[0]))
    summaries=[]
    for method in ("raw","linear","bounded"):
        for length in sorted({r["gap_frames"] for r in rows}):
            summaries.append(dict(method=method,gap_frames=length,
                **aggregate([r for r in rows if r["method"]==method and r["gap_frames"]==length])))
    write_table(output/"summary_by_length.csv",summaries,tuple(summaries[0]))
    grouped=[]
    for method in ("raw","linear","bounded"):
        for length,pattern,side in sorted({(r["gap_frames"],r["pattern"],r["side"]) for r in rows}):
            grouped.append(dict(method=method,gap_frames=length,pattern=pattern,side=side,
                **aggregate([r for r in rows if (r["method"],r["gap_frames"],r["pattern"],r["side"])==(method,length,pattern,side)])))
    write_table(output/"summary_by_pattern.csv",grouped,tuple(grouped[0]))
    write_json(output/"mask_plans.json",dict(schema_version="pose8_masks.v1",seed=seed,plans=[p.to_dict() for p in plans]))
    for filename,arrays in (("predictions.npz",predictions),("masked_inputs.npz",masked_inputs)):
        with (output/filename).open("xb") as stream:
            np.savez_compressed(stream,**arrays)
    write_json(output/"event_evaluation.json",evaluate_events(None))
    write_json(output/"data_inventory.json",[dict(split=split,
        input_metadata=dict(source.metadata),target_metadata=dict(target.metadata),
        input_xy_sha256=sha256(source.xy.tobytes()).hexdigest(),
        target_xy_sha256=sha256(target.xy.tobytes()).hexdigest())
        for source,target,split in pairs])
    write_json(output/"experiment.json",dict(schema_version="pose8_baselines.v1",seed=seed,
        dataset_kind="synthetic_only" if all(s.metadata["is_synthetic"] for s,_,_ in pairs) else "contains_real_data",
        pair_count=len(pairs),test_pairs=len(tests),mask_cases=len(plans),metric_rows=len(rows),
        methods=["raw","linear","bounded"],max_gap_s=max_gap_s,
        bounded_max_gap_frames=bounded_max_gap_frames,
        temporal_smoothing=False,training_performed=False,
        error_scope="artificially hidden joints with valid reference; errors conditional on recovery",
        confidence="NaN for these baselines; original visibility retained separately",
        software_sha256={p.name:file_hash(p) for p in sorted(Path(__file__).parent.glob('*.py'))}))
    lines=["# Synthetic baseline demo" if all(s.metadata["is_synthetic"] for s,_,_ in pairs) else "# Baseline experiment",
        "", "No TCN was trained. No downstream event truth was supplied.",
        "Errors are conditional on recovered points; missing errors are unavailable, not zero.","",
        "| Method | Gap frames | Joint coverage | Position error (px) | Knee MAE (deg) | Hip MAE (deg) |", "|---|---:|---:|---:|---:|---:|"]
    for row in summaries:
        values=[]
        for joint in ("knee","hip"):
            count=sum(row[f"{side}_{joint}_recovered"] for side in ("left","right"))
            values.append(sum((row[f"{side}_{joint}_mae_deg"] or 0)*row[f"{side}_{joint}_recovered"]
                              for side in ("left","right"))/count if count else None)
        formatted=[f"{value:.4f}" if value is not None else "N/A"
                   for value in [row["joint_position_error_px"],*values]]
        coverage=f"{row['joint_coverage']:.1%}" if row['joint_coverage'] is not None else "N/A"
        lines.append(f"| {row['method']} | {row['gap_frames']} | {coverage} | "+" | ".join(formatted)+" |")
    lines += ["", "See metrics.csv for individual Knee/Hip MAE and coverage; summary_by_pattern.csv separates missing-joint patterns.",
        "This is coordinate-gap completion against the supplied reference; it does not establish correction of MediaPipe errors or downstream benefit."]
    with (output/"REPORT.md").open("x",encoding="utf-8") as stream:
        stream.write("\n".join(lines)+"\n")
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    inputs=parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--synthetic",action="store_true",help="Explicitly run procedural synthetic data only")
    inputs.add_argument("--manifest",type=Path,help="Locally prepared pose8_pairs.v1 JSON; no downloads")
    parser.add_argument("--mask-plans",type=Path,help="Reuse saved fixed test masks")
    parser.add_argument("--seed",type=int,default=5810)
    parser.add_argument("--max-gap-s",type=float,default=.15)
    parser.add_argument("--output-root",type=Path,default=Path("outputs/refinement_baselines"))
    args=parser.parse_args()
    run_id=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex[:8]
    output=args.output_root/run_id
    output.mkdir(parents=True,exist_ok=False)
    pairs=create_synthetic_dataset(output) if args.synthetic else load_pairs(args.manifest)
    plans=None
    if args.mask_plans:
        data=json.loads(args.mask_plans.read_text(encoding="utf-8"))
        if data.get("schema_version")!="pose8_masks.v1":
            raise ValueError("Unsupported mask plan version")
        plans=[MaskPlan.from_dict(p) for p in data["plans"]]
    rows=run_experiment(output,pairs,seed=args.seed,fixed_plans=plans,max_gap_s=args.max_gap_s)
    write_json(output/"invocation.json",dict(synthetic=args.synthetic,
        input_manifest=str(args.manifest.resolve()) if args.manifest else None,
        input_manifest_sha256=file_hash(args.manifest) if args.manifest else None,
        fixed_plans_path=str(args.mask_plans.resolve()) if args.mask_plans else None,
        fixed_plans_sha256=file_hash(args.mask_plans) if args.mask_plans else None))
    print(f"Output: {output}\nMetric rows: {len(rows)}; no training or dataset download")


if __name__=="__main__":
    main()
