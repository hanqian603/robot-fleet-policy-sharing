"""Use new held-out simulator placements for the scripted reachability control."""
import csv
import sys
from reference import episode
from stations import LAYOUTS, TASKS, Y_CM, Station, get_task

task_index = int(sys.argv[1])
task, _ = get_task(task_index)
with open(f"reachability-T{task_index+1}.csv","x",newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["layout","station","task","name","base_y_cm","seed","success"])
    for layout in LAYOUTS:
        for station, y in enumerate(Y_CM,1):
            env = Station(task,layout,y,camera=False)
            try:
                for seed in range(20100,20110):
                    success,_,_ = episode(env,task_index,seed)
                    writer.writerow([layout,station,task_index+1,TASKS[task_index],y,seed,int(success)])
                    stream.flush()
            finally:
                env.close()
