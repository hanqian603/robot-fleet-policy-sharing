"""Compare uncompressed training RGB with the stock JPEG evaluation transform."""
import argparse
import csv
from pathlib import Path

from drawer_gate import rollout, starting_observation
from eval_stations import load_policy
from stations import LAYOUTS, Station, Y_CM, get_task


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--thresholds",type=float,nargs="+")
    parser.add_argument("--output",type=Path,default=Path("dev-pixels.csv"))
    parser.add_argument("--horizon",type=int,choices=(2,4,8),default=8)
    parser.add_argument("--hold-steps",type=int,default=0)
    parser.add_argument("--jpeg-only",action="store_true")
    args=parser.parse_args()
    choices_rgb=((False,.5),(True,.5)) if args.thresholds is None else tuple(
        (True,x) for x in args.thresholds)
    if args.jpeg_only:
        choices_rgb=((False,.5),)
    choices=(("recovery",Path("drawer-recovery/checkpoint-600")),
             ("student",Path("drawer-student/checkpoint-480")))
    task,_=get_task(0)
    with args.output.open("x",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(("checkpoint","layout","seed","raw_rgb","grip_threshold","success","steps","peak_opening_m",
                         "closest_handle_m","first_close","first_close_near","close_error_m","close_error_deg"))
        for name,path in choices:
            policy=load_policy(path,"T1","dual",False)
            policy[0].num_open_loop_steps=args.horizon
            for layout in LAYOUTS:
                env=Station(task,layout,Y_CM[0],224)
                try:
                    for seed in (4230,4231):
                        for raw_rgb,threshold in choices_rgb:
                            assert 0 < threshold < 1
                            policy[0].raw_rgb=raw_rgb
                            obs=starting_observation(env,seed=seed)
                            outcome,_=rollout(env,obs,policy,task.language,grip_threshold=threshold,
                                              hold_steps=args.hold_steps)
                            row=(name,layout,seed,int(raw_rgb),threshold,*outcome)
                            writer.writerow(row)
                            stream.flush()
                            print(row,flush=True)
                finally:
                    env.close()
            del policy


if __name__=="__main__":
    main()
