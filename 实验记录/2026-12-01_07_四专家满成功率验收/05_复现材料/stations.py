"""Translation-only LIBERO Panda stations. A fresh hard reset precedes each state."""
from pathlib import Path

import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs.env_wrapper import ControlEnv

TASKS = (
    "open_the_middle_drawer_of_the_cabinet",
    "push_the_plate_to_the_front_of_the_stove",
    "put_the_bowl_on_the_plate",
    "put_the_wine_bottle_on_the_rack",
)
# Nominal position is retained as an internal geometry reference.
Y_CM = (-9, -3, 3, 9)
LAYOUTS = ("moving_table", "fixed_table")


def get_task(number):
    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    idx = next(i for i in range(suite.n_tasks)
               if Path(suite.get_task(i).bddl_file).stem == TASKS[number])
    return suite.get_task(idx), suite.get_task_init_states(idx)


class Station:
    def __init__(self, task, layout, y_cm, resolution=256, camera=True):
        self.layout = layout
        assert layout in LAYOUTS
        self.delta = np.array([0., y_cm / 100, 0.])
        bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        self.env = ControlEnv(bddl_file_name=str(bddl), camera_heights=resolution,
                              camera_widths=resolution, use_camera_obs=camera,
                              has_offscreen_renderer=camera)
        domain = self.env.env
        assert domain.hard_reset and not domain.deterministic_reset
        original_reset = domain._reset_internal

        def reset_positions():
            sim = self.env.sim
            root = sim.model.body_name2id(domain.robots[0].robot_model.root_body)
            assert sim.model.body_parentid[root] == 0
            sim.model.body_pos[root] += self.delta
            sim.forward()
            original_reset()
            if layout == "moving_table":
                names = ["table"] + [obj.root_body for obj in domain.fixtures_dict.values()]
                for name in names:
                    body = sim.model.body_name2id(name)
                    assert sim.model.body_parentid[body] == 0, name
                    sim.model.body_pos[body] += self.delta
                for obj in domain.objects_dict.values():
                    joint = obj.joints[-1]
                    pos = sim.data.get_joint_qpos(joint).copy()
                    assert pos.shape == (7,), joint
                    pos[:3] += self.delta
                    sim.data.set_joint_qpos(joint, pos)
                sim.forward()
        domain._reset_internal = reset_positions

    def reset(self, seed=7):
        self.env.seed(seed)
        return self.env.reset()

    def set_init_state(self, state):
        self.env.set_state(np.asarray(state))
        sim = self.env.sim
        if self.layout == "moving_table":
            for obj in self.env.env.objects_dict.values():
                joint = obj.joints[-1]
                pos = sim.data.get_joint_qpos(joint).copy()
                pos[:3] += self.delta
                sim.data.set_joint_qpos(joint, pos)
        return self.env.regenerate_obs_from_state(self.env.get_sim_state())

    def step(self, action):
        return self.env.step(action)

    def close(self):
        self.env.close()

    def geometry(self):
        sim = self.env.sim
        d = self.env.env
        model = sim.model
        def body_pose(name):
            i = model.body_name2id(name)
            return np.r_[sim.data.body_xpos[i], sim.data.body_xquat[i]].tolist()
        def cam_pose(name):
            i = model.camera_name2id(name)
            return np.r_[sim.data.cam_xpos[i], sim.data.cam_xmat[i].ravel()].tolist()
        assert model.cam_bodyid[model.camera_name2id("agentview")] == 0
        return {"base": body_pose(d.robots[0].robot_model.root_body),
                "front": cam_pose("agentview"), "wrist": cam_pose("robot0_eye_in_hand"),
                "joints": d.robots[0]._joint_positions.tolist(),
                "scene": {name: body_pose(name) for name in ["table"] +
                          [o.root_body for o in (*d.fixtures_dict.values(), *d.objects_dict.values())]},
                "target": sim.data.get_site_xpos("main_table_stove_front_region").tolist()}
