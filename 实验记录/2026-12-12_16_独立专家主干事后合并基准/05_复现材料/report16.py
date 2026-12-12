"""Create the offline paired-results viewer from verified tables."""
import base64,csv,json
from pathlib import Path
code=Path(__file__).resolve().parent
exp=code.parent

def rows(name):
    with (exp/"03_实验数据"/name).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))

def convert():
    cells=rows("matched.csv")
    assert len(cells)==80
    img=[base64.b64encode((exp/"06_原始归档"/f"frames/T{i}.png").read_bytes()).decode() for i in range(1,5)]
    data=dict(layouts=cells,images=img,summary=rows("success.csv"),paired=rows("paired.csv"))
    body=(code/"template16.html").read_text(encoding="utf8").replace("__PAYLOAD__",json.dumps(data,separators=(",",":")))
    (exp/"01_文字记录"/"实验16配对结果.html").write_text(body,encoding="utf8")

if __name__=="__main__":convert()
