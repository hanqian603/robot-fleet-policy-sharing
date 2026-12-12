"""Build a standalone HTML report with embedded, verifiable episode outcomes."""
import base64, csv, json, sys
from pathlib import Path
from verify15 import base,raw,out,verify,validate_states,seeds,read

here=Path(__file__).resolve().parent
preview=len(sys.argv)>1 and sys.argv[1]=="--preview"
if preview:
    rows=[r for sub in ("results","control") for file in (raw/sub).glob("15*_V*.json")
          for r in json.loads(file.read_text())]
    ids=[s for s in seeds if sum(r["seed"]==s for r in rows)==64]
    assert ids
    rows=[r for r in rows if r["seed"] in ids]
    verify(rows,validate_states(),ids)
    target=Path(sys.argv[2])
else:
    rows=read()
    verify(rows,validate_states())
    target=base/"01_文字记录"/"实验15交叉验证.html"
images=[base64.b64encode((raw/f"frames/T1_V{j}.png").read_bytes()).decode() for j in range(1,5)]
records=[[r["method"],r["task"],r["view"],int(r["seed"]),int(r["success"]),int(r["steps"]),
          r["visual_source"],r["motor_source"]] for r in rows]
html=(here/"report_template.html").read_text(encoding="utf8")
html=html.replace("/*__EPISODES__*/",json.dumps(records,separators=(",",":")))
html=html.replace("/*__FRAMES__*/",json.dumps(images))
html=html.replace("__VERSION__", "部分数据 · 排版预览" if preview else "2026.12.12")
target.write_text(html,encoding="utf8",newline="\n")
print(target,len(records))
