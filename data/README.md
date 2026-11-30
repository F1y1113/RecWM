# Episode data

The repository includes 14 complete sample trajectories across three scenarios. Pass the directory containing `train/` and `test/` to `--data`.

```text
data/recwm/
├── train/
│   ├── global_gaming/<id>/{episode.json,evaluation.json,frames/}
│   ├── ego_gaming/<id>/{episode.json,evaluation.json,frames/}
│   └── navigation/<id>/{episode.json,evaluation.json,frames/}
└── test/
    ├── global_gaming/<id>/{episode.json,evaluation.json,frames/}
    ├── ego_gaming/<id>/{episode.json,evaluation.json,frames/}
    └── navigation/<id>/{episode.json,evaluation.json,frames/}
```

| Scenario | Sources |
| --- | --- |
| `global_gaming` | `maze`, `frozenlake`, `minibehavior_printer`, `minibehavior_hamburger`, `minibehavior_packages` |
| `ego_gaming` | `minibehavior_printer`, `minibehavior_hamburger`, `minibehavior_packages` |
| `navigation` | `ReCon`, `GoStanford`, [SCAND](https://www.cs.utexas.edu/~xiao/SCAND/SCAND.html), [HuRoN](https://sites.google.com/view/sacson-review/huron-dataset) |

The Navigation samples include three ReCon and three GoStanford trajectories with their original episode IDs. [Train episodes](recwm/train/navigation) · [Test episodes](recwm/test/navigation)

Gaming IDs end in a trajectory number, as in `maze_grid4_traj422`. Paired MiniBehavior views share an ID and show the full board. The Ego image highlights the cells visible to the agent. In annotations that use `A=[x,y]`, the coordinates give the agent’s column and row.

## Episode format

| Field | Contents |
| --- | --- |
| `id`, `scenario`, `source` | Episode directory name, scenario and source |
| `instruction` | Episode-level language instruction |
| `frames` | Ordered paths relative to the manifest, such as `frames/0000.png` |
| `transitions[i].current_index`, `next_index` | Frame indices before and after the action |
| `transitions[i].action` | Ground-truth action |
| `transitions[i].reasoning` | Four strings in the order `scene`, `progress`, `next_step`, `prediction` |

Gaming uses one special action token per step. Navigation uses forward, lateral and angular displacement in the agent's frame, in meters and radians, with three decimal places. The terminal transition uses `<|goal_reached|>` and repeats the last observation. In navigation it marks the end of the source episode. [Prompts and action spaces](../cfg/domains.json)

For custom inference, provide `id`, `scenario`, `source`, `instruction` and the context frames. Training also requires the annotated transitions.

## Planning references and replay

Each sample stores `evaluation.json` alongside `episode.json` and `frames/`. The evaluator reads it when scoring actions for SR and SPL.

| Samples and references | How actions are scored |
| --- | --- |
| [Maze](recwm/train/global_gaming/maze_grid4_traj422/evaluation.json) · [FrozenLake](recwm/test/global_gaming/fl_level6_env37_traj674/evaluation.json) | The built-in grid replay follows alternative actions on the recorded map, including collisions and holes. |
| Hamburger [Global](recwm/test/global_gaming/hamburger_grid6_traj0298/evaluation.json) / [Ego](recwm/test/ego_gaming/hamburger_grid10_traj1054/evaluation.json) · [Global Printer](recwm/train/global_gaming/printer_grid8_traj0027/evaluation.json) · Packages [Global](recwm/test/global_gaming/packages_grid16_traj1616/evaluation.json) / [Ego](recwm/test/ego_gaming/packages_grid16_traj1616/evaluation.json) | Each reference includes a simulator reset. When actions diverge from the recorded trajectory, the evaluator restores the environment, checks the initial RGB frame and executes the new actions. This requires the [Mini-BEHAVIOR simulator (Gymnasium)](https://github.com/StanfordVL/mini_behavior/tree/66155f42b1f273cab5a6b82e5a007461125e0d26). |
| [Ego Printer](recwm/train/ego_gaming/printer_grid7_env631_traj70631/evaluation.json) | The recorded simulator states cover the expert sequence and its prefixes. A divergent action leaves SR and SPL unavailable. |
| Navigation · [ReCon](recwm/test/navigation/jackal_2019-09-12-15-35-34_42_r01_1_0_2/evaluation.json) · [GoStanford](recwm/train/navigation/no17vc_5_0_6_0_2/evaluation.json) | The evaluator integrates predicted motions from the starting pose and compares the endpoint and path length with recorded odometry. Each episode contains video of the recorded route only. |

See the [planning evaluator](../scripts/metrics_planning.py) for the replay and odometry scoring code.
