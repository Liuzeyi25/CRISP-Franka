# eval_checkpoints.py

```bash
cd /home/pine/bofang/hil-serl/examples
```

```bash
# 评估当前 run 最新的 1 个 by_step ckpt，并写 md
/home/pine/miniconda3/envs/hil-serl-bofang/bin/python eval_checkpoints.py \
  --exp_name insert_the_stick \
  --eval-n-trajs 10
```

```bash
# 评估指定 step，并写 md
/home/pine/miniconda3/envs/hil-serl-bofang/bin/python eval_checkpoints.py \
  --exp_name insert_the_stick \
  --checkpoint-step 1000 \
  --eval-n-trajs 10
```
