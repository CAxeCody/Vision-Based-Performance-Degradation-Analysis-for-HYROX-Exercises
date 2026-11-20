"""Render an existing Wall Ball assessment with a legible upper-right scoreboard."""
import argparse
from pathlib import Path
from hyrox.exercises.wall_ball_overlay import render_video


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--assessment-dir',type=Path,required=True)
    p.add_argument('--output-root',type=Path,default=Path('outputs/wall_ball_videos'))
    p.add_argument('--font',type=Path)
    p.add_argument('--ffmpeg',help='Optional local FFmpeg executable: H.264 and original audio if present')
    a=p.parse_args()
    print(render_video(a.video,a.assessment_dir,a.output_root,font=a.font,ffmpeg=a.ffmpeg))


if __name__=='__main__':main()
