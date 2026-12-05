"""Review five-cycle Wall Ball timing and replay comparable phases from a completed coach run."""
import argparse
from datetime import datetime, timezone
from html import escape
from math import isfinite
from pathlib import Path
from statistics import mean
from uuid import uuid4

import cv2
import numpy as np

from hyrox.exports import write_json
from hyrox.feedback.io import assert_unchanged, load_run, read_json
from hyrox.pose import file_hash


LABELS = {
    "period": "Bottom to next bottom",
    "rise": "Bottom to knee extension proxy",
    "extension_to_boundary": "Knee extension proxy to next segment start",
    "start_to_next_bottom": "Next segment start to next bottom",
    "boundary_to_flexion": "Next segment start to sustained flexion proxy",
    "flexion_to_next_bottom": "Sustained flexion proxy to next bottom",
    "extension_to_flexion": "Knee extension proxy to next sustained flexion proxy",
}


def source_times(path, expected_frames, fps):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Cannot open original recording")
    times = []
    try:
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            times.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
    finally:
        cap.release()
    if (len(times) != expected_frames or len(times) < 2
            or not np.isfinite(times).all() or not np.all(np.diff(times) > 0)):
        raise ValueError("Cannot align decoded source times to the shared frames")
    return times, float(np.max(np.abs(np.diff(times) - 1 / fps)))


def observed(frames, index):
    value = frames[index]["knee_raw_deg"]
    return value not in ("", None) and isfinite(float(value))


def measure_pair(current, following, times, frames):
    bottom = current["bottom_frame"]
    extension = current["extension_frame"]
    boundary = current["end_frame"]
    next_bottom = following["bottom_frame"]
    if boundary != following["start_frame"] or not bottom < extension < boundary < next_bottom:
        raise ValueError("Cycle phases do not meet at the shared boundary")
    flexion = following["flexion_proxy_frame"]
    metrics = following["metrics"]
    use_extension = observed(frames, extension)
    use_flexion = (type(flexion) is int and boundary <= flexion <= next_bottom
                   and observed(frames, flexion)
                   and all(metrics[k]["stable"] and metrics[k]["value"] is not None
                           for k in ("pre_flexion_s", "flexion_to_bottom_s")))
    anchors = {"bottom": bottom, "extension": extension if use_extension else None,
               "next_start": boundary, "next_flexion": flexion if use_flexion else None,
               "next_bottom": next_bottom}
    # Measure across the boundary directly. Moving only the bookkeeping boundary
    # redistributes its two subintervals without changing this elapsed time.
    values = {
        "period": times[next_bottom] - times[bottom],
        "rise": times[extension] - times[bottom] if use_extension else None,
        "extension_to_boundary": times[boundary] - times[extension] if use_extension else None,
        "start_to_next_bottom": times[next_bottom] - times[boundary],
        "boundary_to_flexion": times[flexion] - times[boundary] if use_flexion else None,
        "flexion_to_next_bottom": times[next_bottom] - times[flexion] if use_flexion else None,
        "extension_to_flexion": times[flexion] - times[extension] if use_extension and use_flexion else None,
    }
    return dict(source_frames=anchors,
                source_pts_s={key: times[frame] if frame is not None else None for key, frame in anchors.items()},
                seconds=values)


def summarize_blocks(pairs):
    spans = []
    for pair in pairs:
        if not pair["eligible"]:
            continue
        if (not spans or spans[-1][-1]["to_rep"] != pair["from_rep"]
                or spans[-1][-1]["group"] != pair["group"]):
            spans.append([])
        spans[-1].append(pair)

    blocks, comparisons, tails = [], [], []
    for span, pairs_in_span in enumerate(spans, 1):
        span_blocks = []
        for start in range(0, len(pairs_in_span), 5):
            chunk = pairs_in_span[start:start+5]
            if len(chunk) < 5:
                tails.extend([r["from_rep"], r["to_rep"]] for r in chunk)
                continue
            means = {}
            for key in LABELS:
                values = [r["seconds"][key] for r in chunk]
                means[key] = None if None in values else mean(values)
            begin = chunk[0]["source_pts_s"]["bottom"]
            end = chunk[-1]["source_pts_s"]["next_bottom"]
            if abs((end - begin) / 5 - means["period"]) > 1e-7:
                raise ValueError("Block spans disconnected original frames")
            block = dict(index=len(blocks)+1, span=span, group=chunk[0]["group"], periods=5,
                         from_rep=chunk[0]["from_rep"], to_rep=chunk[-1]["to_rep"],
                         start_s=begin, end_s=end, mean_seconds=means)
            blocks.append(block)
            span_blocks.append(block)
        if len(span_blocks) >= 2:
            first, last = span_blocks[0], span_blocks[-1]
            a, b = first["mean_seconds"], last["mean_seconds"]
            diff = {k: None if a[k] is None or b[k] is None else b[k]-a[k] for k in LABELS}
            comparisons.append(dict(first=first["index"], last=last["index"], change_seconds=diff,
                                    period_change_pct=100*(b["period"]/a["period"]-1)))
    return blocks, comparisons, tails


def pair_reason(current, following, frames, excluded_ids, reviewed, clock_error):
    if not reviewed:
        return "Source view unreviewed"
    if clock_error > .002:
        return "Decoded clock differs from the shared constant-rate timebase"
    if current["rep_id"] in excluded_ids or following["rep_id"] in excluded_ids:
        return "Interval excluded by source or detection review"
    if not current["eligible"] or not following["eligible"]:
        return "Interval withheld by AQA source review"
    if current["comparison_group"] != following["comparison_group"]:
        return "Different camera or comparison groups"
    if current["rep_id"] + 1 != following["rep_id"] or current["end_frame"] != following["start_frame"]:
        return "Shared intervals do not connect"
    if not all(observed(frames, r["bottom_frame"]) for r in (current, following)):
        return "Missing observed knee angle at a squat bottom"
    return None


def analyze(coach_dir, source_override=None):
    coach_dir = Path(coach_dir).resolve()
    manifest = read_json(coach_dir/"manifest.json")
    run = load_run(manifest["source_analysis"])
    assessment_path = Path(manifest["aqa_dir"])/"assessment.json"
    assessment = read_json(assessment_path)
    review = read_json(manifest["review_config"])
    video = Path(source_override or manifest["source_video"]).resolve()
    src_hash = file_hash(video)
    inputs = run["manifest"]
    if (src_hash != manifest["source_sha256"] or src_hash != review["video_sha256"]
            or src_hash != assessment["source_sha256"] or src_hash != inputs["raw_pose_metadata"]["source_sha256"]
            or inputs["run_id"] != assessment["run_id"] or inputs["run_id"] != review["run_id"]
            or inputs["video_id"] != assessment["video_id"] or run["hashes"] != assessment["input_sha256"]
            or run["hashes"] != manifest["shared_input_sha256"] or file_hash(manifest["review_config"]) != manifest["review_config_sha256"]
            or file_hash(manifest["raw_cache_path"]) != manifest["raw_cache_sha256"]
            or inputs["raw_cache_sha256"] != manifest["raw_cache_sha256"]):
        raise ValueError("Frozen source, review, raw cache or shared run identity mismatch")
    records = assessment["records"]
    if [r["rep_id"] for r in records] != [int(r["rep_id"]) for r in run["reps"]]:
        raise ValueError("AQA repetition identities differ from the shared export")
    for record, rep in zip(records, run["reps"]):
        extra = run["rep_extras"][record["rep_id"]]
        if (any(record[k] != int(rep[k]) for k in ("start_frame", "end_frame"))
                or any(record[k] != int(extra[k]) for k in ("bottom_frame", "extension_frame"))):
            raise ValueError("AQA event frames differ from the shared export")
    times, clock_error = source_times(video, len(run["frames"]), run["fps"])
    reviewed = assessment["view_reviewed"] is True and review["view_reviewed"] is True
    exclusions = {r["rep_id"] for r in review.get("exclusions", [])} | set(manifest["detection_error_rep_ids"])
    pairs = []
    for current, following in zip(records, records[1:]):
        reason = pair_reason(current, following, run["frames"], exclusions, reviewed, clock_error)
        row = dict(from_rep=current["rep_id"], to_rep=following["rep_id"], group=current["comparison_group"],
                   eligible=reason is None, reason=reason)
        if reason is None:
            row.update(measure_pair(current, following, times, run["frames"]))
        pairs.append(row)
    blocks, comparisons, tails = summarize_blocks(pairs)
    assert_unchanged(run)
    return dict(coach_dir=str(coach_dir), source_video=str(video), source_sha256=src_hash,
                run_id=inputs["run_id"], shared_input_sha256=run["hashes"], raw_cache_sha256=manifest["raw_cache_sha256"],
                review_sha256=manifest["review_config_sha256"], assessment_sha256=file_hash(assessment_path),
                reviewer=review["reviewer"], view_reviewed=reviewed, fps=run["fps"], frame_count=len(times),
                max_pts_step_difference_s=clock_error, pairs=pairs, blocks=blocks, comparisons=comparisons,
                unblocked_pairs=tails, external_pace_reference=None, coaching_verdict=None)


def replay_button(begin, end, label):
    return f'<button data-start="{begin}" data-stop="{end}">{escape(label)} · {begin:.2f}–{end:.2f} s</button>'


def render(data):
    blocks = data["blocks"]
    body = []
    for comp in data["comparisons"]:
        first, last = (blocks[comp[k]-1] for k in ("first", "last"))
        a, b = first["mean_seconds"], last["mean_seconds"]
        body.append(f'<h2>Compare bottoms {first["from_rep"]}–{first["to_rep"]} and {last["from_rep"]}–{last["to_rep"]}</h2>'
                    f'<p>Average time per cycle went from <b>{a["period"]:.3f}</b> to <b>{b["period"]:.3f} s</b> '
                    f'({comp["period_change_pct"]:+.1f}%).</p>')
        whole = comp["change_seconds"]["extension_to_flexion"]
        if whole is not None:
            body.append(f'<p>From knee extension to the next sustained flexion proxy, the two blocks averaged '
                        f'<b>{a["extension_to_flexion"]:.3f}</b> and <b>{b["extension_to_flexion"]:.3f} s</b> '
                        f'({whole:+.3f} s). The segment boundary divides that interval. Its two parts changed by '
                        f'{comp["change_seconds"]["extension_to_boundary"]:+.3f} and {comp["change_seconds"]["boundary_to_flexion"]:+.3f} s.</p>')
        body.append(f'<p>{replay_button(first["start_s"],first["end_s"],"Play first group")} '
                    f'{replay_button(last["start_s"],last["end_s"],"Play later group")}</p>')
    if not body:
        body.append("<p>No continuous reviewed span has two complete five-period blocks for comparison.</p>")
    headings = ("period", "rise", "extension_to_boundary", "start_to_next_bottom", "extension_to_flexion")
    labels = "".join(f"<th>{LABELS[k]}</th>" for k in headings)
    rows = []
    for block in blocks:
        cells = "".join(f'<td>{block["mean_seconds"][k]:.3f}</td>' if block["mean_seconds"][k] is not None
                        else "<td>Unverified</td>" for k in headings)
        span = f'Bottoms {block["from_rep"]}–{block["to_rep"]}'
        rows.append(f'<tr><td>{replay_button(block["start_s"], block["end_s"], span)}</td>{cells}</tr>')
    details = []
    for pair in data["pairs"]:
        name = f'Bottoms {pair["from_rep"]}–{pair["to_rep"]}'
        if not pair["eligible"]:
            details.append(f'<li>{name} · {escape(pair["reason"])}</li>')
            continue
        t = pair["source_pts_s"]
        if t["extension"] is None or t["next_flexion"] is None:
            details.append(f'<li>{name} · one or both phase markers unavailable</li>')
        else:
            details.append(f'<li>{replay_button(t["extension"],t["next_flexion"],name)} '
                           f'· next segment starts at {t["next_start"]:.2f} s</li>')
    n = sum(p["eligible"] for p in data["pairs"])
    url = escape(Path(data["source_video"]).as_uri(), quote=True)
    return f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Wall Ball pace review</title><style>body{{max-width:940px;margin:2rem auto;padding:0 1rem;font:16px/1.5 system-ui;color:#223643}}video{{display:block;max-width:100%;max-height:405px;background:#192125}}table{{border-collapse:collapse}}.scroll{{overflow-x:auto}}td,th{{padding:.5rem;text-align:left;border-bottom:1px solid #ccd9d9}}button,a{{color:#075c51}}button{{cursor:pointer;margin:.1rem;padding:.3rem .5rem}}li{{margin:.2rem 0}}</style>
<h1>Wall Ball pace review</h1><p>Five bottom-to-bottom periods form one block. Each number is measured in seconds of video playback. Play a block or inspect the extension and flexion markers below.</p>
<video controls preload="metadata" id="movie" src="{url}"></video><a href="{url}">Open original recording</a>
{''.join(body)}<div class="scroll"><table><thead><tr><th>Bottoms</th>{labels}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p>{n} of {len(data["pairs"])} neighboring pairs passed the source checks. {len(data["unblocked_pairs"])} eligible pairs fell outside complete blocks.
Five intervals span six bottoms. The final column crosses the segment boundary and overlaps the preceding columns.</p>
<details><summary>Replay individual knee-extension to next-flexion intervals</summary><ul>{''.join(details)}</ul></details>
<p>The phase markers describe the estimated knee motion. Establishing a catch or a technique issue requires separate evidence from the ball and athlete. Playback speed has no independent calibration in this report.</p>
<p><a href="rhythm.json">All original timestamps and decisions</a> · <a href="{escape((Path(data["coach_dir"])/"report.html").as_uri(),quote=True)}">Source coaching report</a></p>
<script>
const movie=document.getElementById("movie");let generation=0;let stop=null;
function finish(){{const end=stop;stop=null;movie.pause();movie.currentTime=end;}}
function inspectFrame(token){{movie.requestVideoFrameCallback((_,frame)=>{{
  if(token!==generation || stop===null)return;
  if(frame.mediaTime>=stop-0.001)finish();else inspectFrame(token);
}});}}
document.querySelectorAll("button[data-start]").forEach(button=>button.onclick=async()=>{{
  const token=++generation, start=Number(button.dataset.start);
  stop=null;movie.pause();movie.currentTime=start;
  try{{await movie.play();}}catch{{return;}}
  if(generation!==token)return;
  stop=Number(button.dataset.stop);
  if(movie.requestVideoFrameCallback)inspectFrame(token);
}});
movie.addEventListener("timeupdate",()=>{{if(stop!==null && movie.currentTime>=stop)finish();}});
</script></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coach-dir", required=True, type=Path)
    parser.add_argument("--video", type=Path, help="Identical relocated source recording")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/wall_ball_cadence"))
    args = parser.parse_args()
    data = analyze(args.coach_dir, args.video)
    dest = args.output_root.resolve()/data["source_sha256"][:16]/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid4().hex[:8])
    dest.mkdir(parents=True)
    write_json(dest/"rhythm.json", data)
    with (dest/"index.html").open("x", encoding="utf8") as out:
        out.write(render(data))
    print(dest)


if __name__ == "__main__":
    main()
