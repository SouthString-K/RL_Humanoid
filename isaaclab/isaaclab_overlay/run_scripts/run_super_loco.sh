#!/bin/bash
# super_loco full method. usage: run_super_loco.sh 13|15 [ITERS] [NUM_ENVS]
R=${G1_RL_ROOT:?先 export G1_RL_ROOT=<工作目录，含 env/ 与 unitree_rl_lab/>}
export PATH=$R/env/bin:$PATH CONDA_PREFIX=$R/env OMNI_KIT_ACCEPT_EULA=YES
cd $R/unitree_rl_lab
A=$1; IT=${2:-6000}; N=${3:-6144}
S5B=logs/rsl_rl/g1_ftp_walk/2026-10-30_21-35-16_s5b/model_16994.pt
echo "=== SuperLoco-$A $(date) envs=$N iters=$IT"
python -u scripts/rsl_rl/train_super_loco.py --headless --task Unitree-G1-SuperLoco-$A --num_envs $N --max_iterations $IT --run_name full$A --init_s5b $S5B
echo "=== SuperLoco-${A}_DONE $(date) exit=$?"
