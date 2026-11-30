"""Run the scripted controller on the same held-out gate states."""
import csv
import hashlib
import sys

import numpy as np

from reference import episode
from stations import LAYOUTS, Station, Y_CM, get_task


def main():
    layout=sys.argv[1]
    followup="--followup-states" in sys.argv
    assert layout in LAYOUTS
    task,states=get_task(0)
    env=Station(task,layout,Y_CM[0],camera=False)
    try:
        tag="reference-followup" if followup else "reference"
        indices=(*range(2,10), *range(12,24)) if followup else range(30,50)
        with open(f"{tag}-{layout}.csv","x",newline="") as f:
            writer=csv.writer(f)
            writer.writerow(("layout","state_index","state_sha256","success"))
            for index in indices:
                state=states[index]
                result,_,_=episode(env,0,7,initial_state=state)
                key=hashlib.sha256(np.asarray(state).tobytes()).hexdigest()
                writer.writerow((layout,index,key,int(result)))
                f.flush()
    finally:
        env.close()


if __name__=="__main__":
    main()
