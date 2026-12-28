#!/bin/bash
# super_loco v2 (agility ceiling curriculum, curriculum state in ckpt): resume a v1 run.
# usage: run_super_loco_v2.sh 13|15 LOAD_RUN CKPT ITERS NUM_ENVS [SL_STAGE]
R=${G1_RL_ROOT:?先 export G1_RL_ROOT=<工作目录，含 env/ 与 unitree_rl_lab/>}
export PATH=$R/env/bin:$PATH CONDA_PREFIX=$R/env OMNI_KIT_ACCEPT_EULA=YES
cd $R/unitree_rl_lab
A=$1; ST=${6:+--sl_stage $6}
echo "=== SuperLoco-$A v2 resume $2/$3 $(date) envs=$5 iters=$4 $ST"
python -u scripts/rsl_rl/train_super_loco.py --headless --task Unitree-G1-SuperLoco-$A --num_envs $5 --max_iterations $4 --run_name v2_full$A \
  --resume --load_run "^$2\$" --checkpoint "$3" $ST
echo "=== SuperLoco-${A}_v2_DONE $(date) exit=$?"
