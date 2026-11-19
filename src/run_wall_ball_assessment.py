"""Optional Wall Ball depth/human/ball evidence; common analysis remains unchanged."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace
import uuid

from hyrox.pose import load_pose_cache, get_pose, file_hash
from hyrox.pipeline import analyze_pose, export_analysis
from hyrox.exports import write_table, write_json
from hyrox.exercises.wall_ball_depth import DepthModel, MEANINGS, DEFAULT_RED_YELLOW_MARGIN
from hyrox.exercises.wall_ball_assessment import assess_integrated, VERSION
from hyrox.exercises.wall_ball_tracking import validate_annotations, trajectory


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def read_table(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def existing_analysis(directory, pose):
    """Attach evidence to frozen reps without re-segmenting or rewriting CSVs."""
    directory = Path(directory)
    manifest = read_json(directory/'manifest.json')
    if manifest['exercise'] != 'wall_ball' or manifest['pose_variant'] != 'raw':
        raise ValueError('Expected a raw Wall Ball analysis')
    if manifest['raw_cache_sha256'] != file_hash(pose.cache_path) or manifest['raw_pose_metadata'] != pose.metadata:
        raise ValueError('Frozen analysis/cache mismatch')
    reps = read_table(directory/'repetitions.csv')
    extra = read_table(directory/'wall_ball_repetitions.csv')
    for rows in (reps, extra):
        for row in rows:
            if row['video_id'] != manifest['video_id'] or row['run_id'] != manifest['run_id'] or row['exercise'] != 'wall_ball':
                raise ValueError('Frozen row identity mismatch')
            for key in ('rep_id', 'start_frame', 'end_frame', 'bottom_frame'):
                if key in row:
                    row[key] = int(row[key])
    return SimpleNamespace(video_id=manifest['video_id'], run_id=manifest['run_id'], pose_variant='raw',
                           repetitions=reps, exercise_result=SimpleNamespace(supplements=[
                               SimpleNamespace(filename='wall_ball_repetitions.csv', rows=extra)]))


def existing_ball_run(directory, pose):
    directory = Path(directory)
    manifest = read_json(directory/'tracking_manifest.json')
    if manifest['video_sha256'] != pose.metadata['source_sha256'] or manifest['cache_sha256'] != file_hash(pose.cache_path):
        raise ValueError('Tracking video/cache provenance mismatch')
    annotation = read_json(directory/'annotations.json')
    validate_annotations(annotation, pose.metadata['width'], pose.metadata['height'],
                         len(pose.landmarks), pose.metadata['source_sha256'])
    rows = read_table(directory/'ball_trajectory.csv')
    integers = {'frame_index','rep_id','track_segment'}
    numbers = {'timestamp_s','center_x','center_y','bbox_x','bbox_y','bbox_w','bbox_h','tracking_confidence'}
    for row in rows:
        if row['missing_detection'] not in {'True','False'}:
            raise ValueError('Invalid tracking missing flag')
        row['missing_detection'] = row['missing_detection'] == 'True'
        for key in integers | numbers:
            row[key] = None if row[key] == '' else int(row[key]) if key in integers else float(row[key])
    return rows, annotation


def track_video(video, annotation, pose, analysis):
    import cv2
    validate_annotations(annotation, pose.metadata['width'], pose.metadata['height'],
                         len(pose.landmarks), pose.metadata['source_sha256'])
    images = []
    cap = cv2.VideoCapture(str(video))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[:2] != (pose.metadata['height'], pose.metadata['width']):
                raise ValueError('Video/cache image size mismatch')
            images.append(frame)
    finally:
        cap.release()
    if len(images) != len(pose.landmarks):
        raise ValueError('Video/cache frame synchronization mismatch')
    templates = []
    for item in annotation['templates']:
        x,y,w,h = item['bbox']
        templates.append(cv2.cvtColor(images[item['frame']][y:y+h,x:x+w], cv2.COLOR_BGR2GRAY))
    return trajectory(images, templates, annotation, pose.metadata['fps'], analysis.repetitions)


def evidence_images(video, pose, rows, output):
    """Sequential decoding avoids inaccurate random seeking in screen recordings."""
    import cv2
    wanted = {r['bottom_frame']: r for r in rows}
    cap = cv2.VideoCapture(str(video)); index = 0
    colors = {'green':(0,200,0), 'yellow':(0,220,255), 'red':(0,0,255), 'Unverified':(180,180,180)}
    try:
        while wanted:
            ok, image = cap.read()
            if not ok:
                raise ValueError('Could not decode all evidence frames')
            row = wanted.pop(index, None)
            if row is not None:
                color = colors[row['depth_color']]
                for ids in ((11,23,25,27),(12,24,26,28)):
                    pts = []
                    for j in ids:
                        x,y,_,vis = pose.landmarks[index,j]
                        pts.append((round(x*image.shape[1]), round(y*image.shape[0])) if vis >= .7 and 0 <= x < 1 and 0 <= y < 1 else None)
                    for a,b in zip(pts,pts[1:]):
                        if a is not None and b is not None:
                            cv2.line(image,a,b,color,2)
                    for p in pts:
                        if p is not None:cv2.circle(image,p,4,color,-1)
                # Put labels on a separate panel so portrait videos remain readable.
                import numpy as np
                panel = np.zeros((153,max(640,image.shape[1]),3),dtype=np.uint8)
                depth_result = 'PASS' if row['depth_acceptable'] is True else 'FAIL' if row['depth_acceptable'] is False else 'UNVERIFIED'
                lines = [f"Rep {row['rep_id']} | bottom {index/pose.metadata['fps']:.2f}s",
                         f"Depth: {row['depth_color']} | {depth_result} ({row['depth_source']})",
                         f"MLP raw: {row['depth_model_raw_color']} -> decision: {row['depth_model_color']}",
                         f"Overall: {row['overall_validity']} | target: {row['target_criterion_status']}",
                         "Yellow = acceptable borderline; overall also needs target evidence"]
                for k,line in enumerate(lines):cv2.putText(panel,line,(8,25+k*28),cv2.FONT_HERSHEY_SIMPLEX,.48,color,1,cv2.LINE_AA)
                canvas = np.zeros((image.shape[0]+153,panel.shape[1],3),dtype=np.uint8)
                canvas[:image.shape[0],:image.shape[1]] = image;canvas[image.shape[0]:] = panel
                path = output/f"rep_{row['rep_id']:03d}_depth.png"
                ok, encoded = cv2.imencode('.png',canvas)
                if not ok:raise RuntimeError('PNG encoding failed')
                with path.open('xb') as stream:stream.write(encoded.tobytes())
            index += 1
    finally:
        cap.release()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',type=Path)
    parser.add_argument('--pose-cache',type=Path)
    parser.add_argument('--cache-dir',type=Path,default=Path('outputs/pose_cache'))
    parser.add_argument('--analysis-dir',type=Path,help='Reuse frozen reps; export only evidence referencing that run')
    parser.add_argument('--depth-checkpoint',type=Path,help='Optional semantic red/yellow/green checkpoint')
    parser.add_argument('--depth-red-yellow-margin',type=float,default=DEFAULT_RED_YELLOW_MARGIN,
                        help='User-calibrated red/yellow score-gap tolerance (default .03); 0 restores original argmax')
    parser.add_argument('--evidence-reviews',type=Path)
    parser.add_argument('--view-reviewed',action='store_true',help='Reviewer checked subject identity and suitability of view; not camera correction')
    ball = parser.add_mutually_exclusive_group()
    ball.add_argument('--ball-run',type=Path,help='Import existing Phase 4B tracking, verifying provenance')
    ball.add_argument('--tracking-annotations',type=Path,help='Run existing template tracker; requires --video')
    parser.add_argument('--ball-policy',choices=('height_and_return','review_only'),default='height_and_return')
    parser.add_argument('--policy',choices=('project','strict'),default='project')
    parser.add_argument('--output-root',type=Path,default=Path('outputs/wall_ball_assessment'))
    parser.add_argument('--evidence-images',action='store_true',help='Sequentially decode --video for bottom evidence images')
    parser.add_argument('--overlay-video',action='store_true',help='Export video with upper-right time, Rep and depth counters')
    parser.add_argument('--overlay-ffmpeg',help='Optional local FFmpeg path to preserve audio and encode H.264')
    args = parser.parse_args(argv)
    if not args.video and not args.pose_cache:parser.error('Provide --video and/or --pose-cache')
    if (args.tracking_annotations or args.evidence_images or args.overlay_video) and not args.video:parser.error('This operation requires --video')
    pose = load_pose_cache(args.pose_cache) if args.pose_cache else get_pose(args.video,args.cache_dir)
    cache_hash = file_hash(pose.cache_path)
    if args.video and file_hash(args.video) != pose.metadata['source_sha256']:
        raise ValueError('Video/cache identity mismatch')
    analysis = existing_analysis(args.analysis_dir,pose) if args.analysis_dir else analyze_pose(pose,'wall_ball')
    model = DepthModel(args.depth_checkpoint,red_yellow_margin=args.depth_red_yellow_margin) if args.depth_checkpoint else None
    reviews = read_json(args.evidence_reviews) if args.evidence_reviews else None
    rows,annotation = None,None
    if args.ball_run:rows,annotation = existing_ball_run(args.ball_run,pose)
    if args.tracking_annotations:
        annotation = read_json(args.tracking_annotations)
        rows = track_video(args.video,annotation,pose,analysis)
    result = assess_integrated(pose,analysis,model=model,review_document=reviews,
        ball_rows=rows,target=annotation['target'] if annotation else None,view_reviewed=args.view_reviewed,
        policy=args.policy,ball_policy=args.ball_policy)
    assessment_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
    if args.analysis_dir:
        output = args.output_root/analysis.video_id/assessment_id
        output.mkdir(parents=True,exist_ok=False)
    else:
        output = export_analysis(analysis,pose,args.output_root)
    for name,items in [('validity.csv',result.rows),('validity_checks.csv',result.checks),('review_join_audit.csv',result.reviews),
                       ('ball_trajectory.csv',result.ball_rows),('contact_evidence.csv',result.contact_rows),('possible_contact_events.csv',result.contact_events)]:
        if items:write_table(output/name,items,tuple(items[0]))
        else:write_json(output/(name+'.empty.json'),{'rows':0})
    if reviews is not None:write_json(output/'evidence_reviews.json',reviews)
    if annotation is not None:write_json(output/'annotations.json',annotation)
    inputs = {}
    for name,path in [('reviews',args.evidence_reviews),('checkpoint',args.depth_checkpoint),('tracking_annotations',args.tracking_annotations)]:
        if path:inputs[name] = dict(path=str(path.resolve()),sha256=file_hash(path))
    for name,directory,files in [('analysis',args.analysis_dir,('manifest.json','repetitions.csv','wall_ball_repetitions.csv')),
                                ('ball_run',args.ball_run,('tracking_manifest.json','annotations.json','ball_trajectory.csv'))]:
        if directory:inputs[name] = {f:dict(path=str((directory/f).resolve()),sha256=file_hash(directory/f)) for f in files}
    write_json(output/'assessment_manifest.json',dict(version=VERSION,assessment_id=assessment_id,
        video_sha256=pose.metadata['source_sha256'],run_id=analysis.run_id,raw_cache_path=str(pose.cache_path.resolve()),
        raw_cache_sha256=cache_hash,policy=args.policy,ball_policy=args.ball_policy,view_reviewed=args.view_reviewed,
        depth_semantics=MEANINGS,inputs=inputs,segmentation_changed=False,shared_schema_changed=False,
        depth_decision_policy=dict(name='red_yellow_boundary_v1',red_yellow_margin=args.depth_red_yellow_margin,
            calibration='User-reviewed WB259838 frame366 (12.20s); not independent evaluation'),
        project_conditions=['squat_depth','target_criterion'],strict_conditions=['squat_depth','extension','target_contact','rule_context'],
        limitation='Experimental MLP and image proxies; project Valid is not strict competition certification. Scores are uncalibrated.',
        source_sha256={str(p.name):file_hash(p) for p in (Path(__file__),Path(__file__).parent/'hyrox/exercises/wall_ball_depth.py',Path(__file__).parent/'hyrox/exercises/wall_ball_assessment.py')}))
    if args.evidence_images:evidence_images(args.video,pose,result.rows,output)
    if args.overlay_video:
        from hyrox.exercises.wall_ball_overlay import render_video
        print('Annotated video:',render_video(args.video,output,output/'video',ffmpeg=args.overlay_ffmpeg))
    if file_hash(pose.cache_path) != cache_hash:raise RuntimeError('Raw cache changed during assessment')
    print(output)
    for row in result.rows:
        print(f"Rep {row['rep_id']}: depth={row['depth_color']} [{row['depth_source']}] target={row['target_criterion_status']} overall={row['overall_validity']} ({args.policy})")
    return output


if __name__ == '__main__':
    main()
