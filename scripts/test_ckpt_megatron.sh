#!/bin/bash
# 快速测试 Megatron checkpoint 保存是否正常
# 跑 3 步，第 2 步存 ckpt
cp scripts/internal/code_rl_megatron_dense.sh /tmp/_test_ckpt.sh
sed -i 's/save_freq=50/save_freq=2/' /tmp/_test_ckpt.sh
sed -i 's/test_freq=50/test_freq=999/' /tmp/_test_ckpt.sh
sed -i 's/total_epochs=3/total_epochs=1/' /tmp/_test_ckpt.sh
sed -i 's/val_before_train=True/val_before_train=False/' /tmp/_test_ckpt.sh
sed -i 's/code_rl_4b_megatron/code_rl_4b_ckpt_test/' /tmp/_test_ckpt.sh
bash /tmp/_test_ckpt.sh
