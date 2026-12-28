#!/bin/bash
# super_loco v3 stage A (anti-drift + agility). usage: run_super_loco_v3.sh 13|15 V2_CKPT ITERS NUM_ENVS
R=${G1_RL_ROOT:?先 export G1_RL_ROOT=<工作目录，含 env/ 与 unitree_rl_lab/>}
export PATH=$R/env/bin:$PATH CONDA_PREFIX=$R/env OMNI_KIT_ACCEPT_EULA=YES
cd $R/unitree_rl_lab
A=$1
echo "=== SuperLoco-$A v3A from $2 $(date) envs=$4 iters=$3"
python -u scripts/rsl_rl/train_super_loco.py --headless --task Unitree-G1-SuperLoco-$A --num_envs $4 --max_iterations $3 --run_name v3a_full$A --init_v2 $2
echo "=== SuperLoco-${A}_v3A_DONE $(date) exit=$?"
