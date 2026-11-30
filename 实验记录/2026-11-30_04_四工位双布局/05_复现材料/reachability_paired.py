"""Check task completion using the exact initial states of the new policy pilot."""
import csv
import hashlib

import numpy as np

from reference import episode
from stations import LAYOUTS, TASKS, Y_CM, Station, get_task

with open("reachability-paired.csv","x",newline="") as stream:
    writer=csv.writer(stream)
    writer.writerow(["layout","station","task","name","base_y_cm","state_index","state_sha256","success"])
    for t,name in enumerate(TASKS):
        task,states=get_task(t)
        for layout in LAYOUTS:
            for station,y in enumerate(Y_CM,1):
                env=Station(task,layout,y,camera=False)
                try:
                    for index in (10,11):
                        state=states[index]
                        result,_,_=episode(env,t,7,initial_state=state)
                        digest=hashlib.sha256(np.asarray(state).tobytes()).hexdigest()
                        writer.writerow([layout,station,t+1,name,y,index,digest,int(result)])
                        stream.flush()
                finally:
                    env.close()
