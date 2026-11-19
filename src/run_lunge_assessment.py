"""Optional lunge depth and temporal assessment. Baseline segmentation is reused."""
import argparse
from pathlib import Path
from hyrox.contracts import Options
from hyrox.pose import get_pose,load_pose_cache,file_hash
from hyrox.pipeline import analyze_pose,export_analysis
from hyrox.exports import write_table,write_json
from hyrox.exercises.sandbag_lunge_assessment import assess,load_model,VERSION
from hyrox.exercises.sandbag_lunge_depth import FEATURES,FEATURE_VERSION,MEANINGS


def run(pose,output_root,*,checkpoint=None,view_reviewed=False):
    cache_hash = file_hash(pose.cache_path)
    analysis = analyze_pose(pose,'sandbag_lunge',Options())
    model = load_model(checkpoint) if checkpoint else None
    rows,proxies,temporal,trends = assess(pose,analysis,model=model,view_reviewed=view_reviewed)
    output = export_analysis(analysis,pose,output_root)
    fields = ('schema_version','run_id','video_id','exercise','rep_id','start_frame','end_frame','bottom_frame',
        'bottom_s','depth_color','depth_source','depth_feature_side','depth_feature_coverage','depth_score_margin',
        'model_sha256','overall_validity','view_reviewed','reason','depth_score_red','depth_score_yellow','depth_score_green')+FEATURES
    write_table(output/'lunge_depth_assessment.csv',rows,fields)
    write_table(output/'lunge_depth_proxies.csv',proxies,('frame_index','timestamp_s','side','knee_ankle_gap_torso','visibility'))
    temporal_fields = ('run_id','video_id','exercise','rep_id','bottom_s','leading_leg','duration_s','descent_s','ascent_s',
        'ascent_descent_ratio','previous_detected_bottom_interval_s','feature_reliability','eligible_for_trend',
        'left_knee_rom_deg','right_knee_rom_deg','left_max_torso_lean_deg','right_max_torso_lean_deg')
    write_table(output/'lunge_temporal_features.csv',temporal,temporal_fields)
    write_json(output/'lunge_temporal_summary.json',dict(groups=trends,
        limitation='Detected reps only; missing detections bias trends and intervals. No fatigue score or coordinated-motion classifier.',
        interval_semantics='Previous detected bottom, not guaranteed consecutive true repetitions.'))
    write_json(output/'lunge_assessment_manifest.json',dict(version=VERSION,feature_version=FEATURE_VERSION,
        run_id=analysis.run_id,video_id=analysis.video_id,video_sha256=pose.metadata['source_sha256'],
        raw_cache_path=str(pose.cache_path.resolve()),raw_cache_sha256=cache_hash,
        checkpoint=dict(path=str(Path(checkpoint).resolve()),sha256=model.sha256) if model else None,
        supported_model_classes=list(model.classes) if model else [],
        red_class_trained=('red' in model.classes) if model else False,
        depth_semantics=MEANINGS,view_reviewed=view_reviewed,depth_decision='argmax; no inherited Wall Ball calibration margin',
        segmentation_changed=False,shared_schema_changed=False,
        status='experimental_model_enabled' if model else 'awaiting_human_depth_labels_and_training',
        limitation='Projected rear-knee gap is not physical ground contact. Unknown evidence stays Unverified; common validity unchanged.',
        source_sha256={p.name:file_hash(p) for p in (Path(__file__),Path(__file__).parent/'hyrox/semantic_mlp.py',
            Path(__file__).parent/'hyrox/exercises/sandbag_lunge_depth.py',Path(__file__).parent/'hyrox/exercises/sandbag_lunge_assessment.py')}))
    if file_hash(pose.cache_path)!=cache_hash:raise RuntimeError('Raw cache changed')
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--video',type=Path)
    inputs.add_argument('--pose-cache',type=Path)
    parser.add_argument('--cache-dir',type=Path,default=Path('outputs/pose_cache'))
    parser.add_argument('--output-root',type=Path,default=Path('outputs/lunge_assessment'))
    parser.add_argument('--depth-checkpoint',type=Path)
    parser.add_argument('--view-reviewed',action='store_true',help='Human verified target-person identity and suitability of camera view')
    parser.add_argument('--overlay-video',action='store_true',help='Requires --video; silent diagnostic video')
    args = parser.parse_args(argv)
    if args.overlay_video and not args.video:parser.error('--overlay-video requires --video')
    pose = load_pose_cache(args.pose_cache) if args.pose_cache else get_pose(args.video,args.cache_dir)
    output = run(pose,args.output_root,checkpoint=args.depth_checkpoint,view_reviewed=args.view_reviewed)
    if args.overlay_video:
        from hyrox.exercises.sandbag_lunge_overlay import render
        render(args.video,pose,output)
    print(output)
    return output


if __name__=='__main__':
    main()
