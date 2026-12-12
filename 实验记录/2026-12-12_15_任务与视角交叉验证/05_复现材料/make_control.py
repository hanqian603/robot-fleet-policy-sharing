"""Build the extra arm from the exact main loop to keep simulator and batching identical."""
from pathlib import Path

def variant(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)

if __name__=="__main__":
    p=Path(__file__).resolve().parent
    s=(p/"eval15.py").read_text()
    for old,new in [
        ('res=root/"results"','res=root/"control"'),
        ('root/"goal"','root/"goal_control"'),
        ('for n in range(3):','for n in range(1):'),
        ('method=methods[(n+s+j)%3]', 'method="anchor"'),
        ('visual=f"T1V{j+1}" if method=="compose" else motor','visual=f"T1V{i+1}"'),
        ('k=f"mix{i+1}{j+1}" if method=="compose" else rows[i]["motor_source"]','k=f"mix{i+1}{i+1}"'),
        ('if s==0 and n==0:', 'if False:'),
        ('/384 ', '/128 '),
        ('len(allrows)==384','len(allrows)==128'),
        ('old=res/"sha256.json"', 'assert manifest==json.loads((root/"results/sha256.json").read_text())\n    old=res/"sha256.json"')
    ]:
        s=variant(s,old,new)
    (p/"anchor15.py").write_text(s)
