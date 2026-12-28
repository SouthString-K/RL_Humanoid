#!/bin/bash
# resume a v3 run (curriculum state restored from ckpt infos). usage: run_super_loco_v3_resume.sh 13|15 LOAD_RUN CKPT ITERS NUM_ENVS
R=${G1_RL_ROOT:?先 export G1_RL_ROOT=<工作目录，含 env/ 与 unitree_rl_lab/>}
export PATH=$R/env/bin:$PATH CONDA_PREFIX=$R/env OMNI_KIT_ACCEPT_EULA=YES
cd $R/unitree_rl_lab
A=$1
echo "=== SuperLoco-$A v3A resume $2/$3 $(date) envs=$5 iters=$4"
python -u scripts/rsl_rl/train_super_loco.py --headless --task Unitree-G1-SuperLoco-$A --num_envs $5 --max_iterations $4 --run_name v3a_full$A \
  --resume --load_run "^$2\$" --checkpoint "$3" "${@:6}"
echo "=== SuperLoco-${A}_v3A_DONE $(date) exit=$?"
