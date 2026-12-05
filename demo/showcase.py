"""Make the three audience-facing files from a completed Wall Ball coach run."""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from review_wall_ball_cadence import source_times, observed
from hyrox.aqa.ascent_replay import ascent_replays
from hyrox.feedback.io import load_run
from hyrox.pose import file_hash


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def number(value):
    try:
        value = float(value)
    except (ValueError, TypeError):
        return None
    return value if math.isfinite(value) else None


def measurements(assessment, wall_reps, validity, frames, times, errors):
    reps = {int(r["rep_id"]): r for r in wall_reps}
    labels = {int(r["rep_id"]): r for r in validity}
    groups = {rid: g["group_id"] for g in assessment["comparison_groups"] for rid in g["rep_ids"]}
    points, previous = [], None
    for r in sorted(assessment["records"], key=lambda a:a["rep_id"]):
        rid, bottom = r["rep_id"], r["bottom_frame"]
        v, wr = labels.get(rid, {}), reps.get(rid, {})
        ok = rid not in errors and not r.get("exclusion_reason")
        seen = ok and 0 <= bottom < len(frames) and observed(frames, bottom)
        group = groups.get(rid) if r.get("eligible") and seen else None
        depth = number(wr.get("depth_at_bottom_torso")) if seen and wr.get("depth_observation") != "UNVERIFIED" else None
        gap = r.get("metrics", {}).get("knee_hip_progress_gap", {})
        coordination = number(gap.get("value")) if group is not None and gap.get("stable") else None
        period = None
        if (group is not None and previous and previous["group"]==group and previous["id"]+1==rid
                and previous["end"]==r["start_frame"] and times is not None):
            elapsed = times[bottom]-times[previous["bottom"]]
            if elapsed > 0:
                period = elapsed
        point = dict(id=rid, group=group, start=r["start_frame"], end=r["end_frame"], bottom=bottom, depth=depth,
                     coordination=coordination,
                     color=v.get("depth_color","unverified").lower() if ok else "unverified",
                     period_s=period, speed=60/period if period else None)
        points.append(point)
        previous=point
    return points


COLORS={"green":"#13795B","yellow":"#D79610","red":"#C94743","unverified":"#88939B"}


def draw(points, destination):
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False}):
        fig,axes=plt.subplots(3,1,figsize=(10,6.5),sharex=True)
        top,_,bottom=axes
        fig.subplots_adjust(left=.14,right=.97,top=.80,bottom=.13,hspace=.79)
        fig.text(.055,.94,"How did the set change?",fontsize=22,fontweight="bold",color="#172F36")
        fig.text(.055,.89,"One point per repetition. Compare movement within the same camera view.",
                 fontsize=10,color="#445B62")
        labels=(("depth","Form  ·  Squat depth at the bottom","Hip below knee\n(% of torso length)"),
                ("coordination","Form  ·  Knee–hip coordination on the rise","Difference in joint\nprogress (%)"),
                ("speed","Speed  ·  Repetition pace","Pace\n(reps/min)"))
        for ax,(key,title,ylabel) in zip(axes,labels):
            ax.set_axisbelow(True);ax.grid(axis="y",color="#DFE7E9")
            ax.tick_params(length=0,pad=5,labelcolor="#455A62")
            ax.set_title(title,loc="left",fontweight="bold",color="#1A343C",pad=7)
            ax.set_ylabel(ylabel,color="#344F58");ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            if key in {"depth","coordination"}:
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
            valid=[p for p in points if p[key] is not None]
            for first,second in zip(points,points[1:]):
                if (first[key] is not None and second[key] is not None and second["id"]==first["id"]+1
                        and first["group"] is not None and first["group"]==second["group"] and first["end"]==second["start"]):
                    ax.plot([first["id"],second["id"]],[first[key],second[key]],lw=1.8,
                            color={"depth":"#94A7A7","coordination":"#8575A2","speed":"#407698"}[key])
            if valid:
                for p in valid:
                    col=(COLORS.get(p["color"],COLORS["unverified"]) if key=="depth" else
                         "#796390" if key=="coordination" else "#316989")
                    ax.scatter(p["id"],p[key],s=43,color=col,edgecolor="white",linewidth=.9,zorder=3)
                values=[p[key] for p in valid]
                pad=max((max(values)-min(values))*.20, {"depth":.025,"coordination":.01,"speed":1.}[key])
                lo=min(values)-pad
                ax.set_ylim(max(0,lo) if key=="coordination" else lo, max(values)+pad)
            else:
                ax.set_yticks([])
                ax.text(.5,.5,"No reliable measurements in this view",transform=ax.transAxes,
                        ha="center",va="center",color="#607279")
        handles=[Line2D([],[],marker="o",linestyle="",color=COLORS[k],label=l)
                 for k,l in [("green","Sufficient"),("yellow","Borderline pass"),("red","Insufficient")]]
        top.legend(handles=handles,loc="lower right",bbox_to_anchor=(1.0,1.01),ncol=3,frameon=False,
                   fontsize=8,handletextpad=.15,columnspacing=1.1,borderpad=0)
        ids=[p["id"] for p in points]
        bottom.set_xlim((min(ids)-.45,max(ids)+.45) if ids else (.55,1.45))
        if ids and len(ids)<=22:bottom.set_xticks(ids)
        else:bottom.xaxis.set_major_locator(MaxNLocator(nbins=12,integer=True))
        bottom.set_xlabel("Repetition",fontweight="bold",color="#344F58")
        fig.text(.055,.025,"A smaller progress difference means the knee and hip opened more closely together. Pace uses consecutive squat bottoms.",
                 fontsize=8.5,color="#506971")
        fig.savefig(destination,dpi=155,facecolor="white")
        plt.close(fig)


def _player_interval(review, event, player_times):
    if player_times is None:
        return (review.get("player_intervals_s") or {}).get(event)
    frames=(review.get(event) or {}).get("clip_frames") or []
    if len(frames)==2 and all(type(f) is int for f in frames) and 0 <= frames[0] <= frames[1] < len(player_times):
        return [player_times[f] for f in frames]
    return None


def feedback(assessment, coaching, manifest, feedback_rows, rises=(), *, player_times=None):
    bad=set(manifest["detection_error_rep_ids"])
    plans={p["rep_id"]:p for p in coaching["plans"]}
    accepted=[r for r in feedback_rows if int(r["rep_id"]) not in bad]
    tips=[]
    for row in accepted:
        if row["correction_offered"].lower()=="true" and row["action"]:
            tips.append(f"Rep {row['rep_id']}: {row['action']}")
            break
    for card in coaching.get("depth_feedback",[]):
        rid=card["rep_id"]
        if rid in bad:continue
        frame=card.get("frame")
        stamp=card["timestamp_s"] if player_times is None else (
            player_times[frame] if type(frame) is int and 0<=frame<len(player_times) else None)
        when=f", {stamp:.1f} s" if stamp is not None else ""
        tips.append(f"Rep {rid}{when}. Replay the squat bottom and check the hip against the knee. "
                    + ("Your review marked this depth insufficient." if card["source"]=="human_review" else
                       "The depth classifier flagged this rep as shallow."))
        break
    ascent_tip = next((row["suggestion"] for row in rises if row["suggestion"]), None)
    receiving_tip = None
    for outcome in coaching["outcomes"]:
        rid=outcome["rep_id"]
        if rid in bad:continue
        review=outcome.get("receiving_evidence") or {}
        bend=_player_interval(review,"bend",player_times)
        receipt=_player_interval(review,"receipt",player_times)
        if review.get("state") != "bent_before_overlap" or not bend or not receipt or not any(
            r["rep_id"]==str(rid) and r["feedback_type"]=="observation" for r in accepted
        ):
            continue
        if bend[1]>=receipt[0]:continue
        receiving_tip = (f"Rep {rid}, {bend[0]:.2f}–{receipt[1]:.2f} s. Replay the return of the ball "
                         "and check how bent your knees are as it approaches your hands.")
        facts={f["metric"]:f for f in plans[rid]["facts"]}
        before,down=facts.get("pre_flexion_s"),facts.get("flexion_to_bottom_s")
        if before and down and plans[rid]["category"]=="pre_flexion_s":
            tips.append(f"Compare the start of reps {plans[rid]['reference_rep_id']} and {rid}. "
                        f"Time before sustained knee bend was {before['reference']:.2f} s and {before['target']:.2f} s, respectively. "
                        f"Once the knees bent, the times to the bottom differed by {abs(down['difference']):.2f} s.")
        break
    if ascent_tip:
        tips.append(ascent_tip)
    if receiving_tip:
        tips.append(receiving_tip)
    if not tips:
        for r in accepted:
            if r["feedback_type"]=="observation" and r["next_check"] and r["review_status"] not in {"withheld","detection_error"}:
                tips.append(f"Rep {r['rep_id']}: {r['next_check']}")
                break
    if not tips and bad:
        tips.append("Check athlete tracking on rep(s) "+", ".join(map(str,sorted(bad)))+". Those reps are excluded from form comparisons.")
    if not tips and not assessment["view_reviewed"]:
        tips.append("Check that the camera follows the same athlete, then use the reviewed input folder to compare repetitions.")
    if not tips:
        tips.append("The available comparisons do not support a specific technique change.")
    status=manifest["model_status"]
    if status=="failed":note="Local visual review was unavailable. Only recorded measurements or saved evidence are shown."
    elif status=="disabled":note="Local visual review was switched off for this run."
    elif not manifest["visual_review_rep_ids"]:note="No repetitions qualified for local visual comparison."
    elif status.startswith("completed"):note=f"Local model reviewed {len(manifest['visual_review_rep_ids'])} selected comparisons."
    else:note=f"Local visual review: {status}."
    if not any(r["correction_offered"].lower()=="true" for r in accepted):
        note+=" No visual technique correction was supported."
    if manifest.get("receiving_comparison") and receiving_tip in tips[:3]:
        note+=" Replay times use the saved frame review for this recording."
    return tips[:3],note


def build(run,destination):
    run,destination=Path(run),Path(destination)
    m=read(run/"manifest.json");source=Path(m["source_analysis"])
    a=read(Path(m["aqa_dir"])/"assessment.json");c=read(run/"coaching.json")
    shared=load_run(source)
    frame=shared["frames"]; video=Path(m["source_video"])
    if file_hash(video)!=m["source_sha256"]:raise ValueError("Recording identity mismatch")
    if m["shared_input_sha256"]!=shared["hashes"] or a["source_sha256"]!=m["source_sha256"]:
        raise ValueError("Coach report and shared analysis have different source inputs")
    overlay=Path(m["annotated_video"]); vm=read(overlay.parent/"manifest.json")
    if vm["source_sha256"]!=m["source_sha256"] or vm["output_sha256"]!=file_hash(overlay):raise ValueError("Overlay identity mismatch")
    try:times,_=source_times(video,len(frame),a["fps"])
    except ValueError:times=None
    try:player_times,_=source_times(overlay,len(frame),a["fps"])
    except ValueError:player_times=[]
    errors=set(m["detection_error_rep_ids"])
    pts=measurements(a,shared["rep_extras"].values(),rows(Path(m["validity_dir"])/"validity.csv"),
                     frame,times,errors)
    rises=ascent_replays(shared,a,c,times,errors,player_times=player_times)
    tips,note=feedback(a,c,m,rows(run/"coaching_review_blank.csv"),rises,player_times=player_times)
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        prepared=Path(temp)/"ready";prepared.mkdir()
        shutil.copyfile(overlay,prepared/"01_annotated.mp4")
        draw(pts,prepared/"02_quality_and_speed.png")
        (prepared/"03_coaching.txt").write_text("Coaching suggestions\n\n"+"\n\n".join(
            f"{i}. {t}" for i,t in enumerate(tips,1))+"\n",encoding="utf-8")
        audit=json.dumps({"source_sha256":m["source_sha256"],"run_id":a["run_id"],
            "rows":pts,"source_clock":"decoded PTS" if times else "unavailable","tips":tips,
            "replay_clock":"decoded annotated video PTS" if player_times else "unavailable",
            "rise_replays":rises,"displayed_rise_rep_ids":[r["rep_id"] for r in rises if r["suggestion"] in tips],
            "review_status":note},indent=2,allow_nan=False)
        receipt=run/"showcase_form_pace_v4.json"
        if receipt.exists():
            if receipt.read_text(encoding="utf-8")!=audit:raise ValueError("Existing showcase audit differs")
        else:
            with receipt.open("x",encoding="utf-8") as stream:stream.write(audit)
        prepared.rename(destination)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path);parser.add_argument("destination",type=Path)
    args=parser.parse_args();build(args.run,args.destination)
