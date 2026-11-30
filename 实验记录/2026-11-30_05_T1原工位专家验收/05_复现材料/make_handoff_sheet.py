"""Show sampled frames from actual drawer-policy handoff recordings."""
import csv
from pathlib import Path

import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

EXPERIMENT = Path(__file__).resolve().parents[1]
ROOT = EXPERIMENT/"02_图片与回放"
PHASES = (("reset","Original reset"),("aligned","Aligned, gripper open"),
          ("after_grip","After the scripted grasp"),("during_pull","During scripted pull"))


def main():
    with (EXPERIMENT/"03_实验数据"/"handoff.csv").open(newline="") as log:
        outcomes={r["phase"]:int(r["success"]) for r in csv.DictReader(log)
                  if r["seed"]=="1510" and r["layout"]=="fixed_table"}
    assert len(outcomes)==len(PHASES)
    canvas=Image.new("RGB",(1130, 614),"white")
    draw=ImageDraw.Draw(canvas)
    heading=ImageFont.load_default(19)
    label=ImageFont.load_default(15)
    draw.text((18,12),"T1 handoff probe | Fixed-table layout | Seed 1510",font=heading,fill="#152238")
    draw.text((18,303),"Last policy frame",font=label,fill="#152238")
    for i,(phase,name) in enumerate(PHASES):
        x=18+i*278
        path=ROOT/"probe-clips"/f"fixed_table-{phase}.mp4"
        with imageio.get_reader(path) as video:
            for y,frame in ((65,0),(326,video.count_frames()-1)):
                picture=Image.fromarray(video.get_data(frame)).convert("RGB")
                canvas.paste(picture,(x,y))
        draw.text((x,42),name,font=label,fill="#152238")
        draw.text((x,557),"Succeeded" if outcomes[phase] else "Failed",
                  font=label,fill="#152238")
    draw.text((18,586),"Top row shows the state given to the policy. Bottom row shows the recorded outcome.",
              font=label,fill="#152238")
    canvas.save(ROOT/"T1-handoff.png")


if __name__=="__main__":
    main()
