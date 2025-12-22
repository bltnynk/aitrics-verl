set -x

export ACCELERATE_LOG_LEVEL=info
export HYDRA_FULL_ERROR=1

# Setup wandb and hf
HF_TOKEN=""
WANDB_TOKEN=""

# Login to wandb and hugginface using the provided tokens
export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN" && \
export WANDB_API_KEY="$WANDB_TOKEN"
hf auth login --token "$HF_TOKEN" && \
wandb login "$WANDB_TOKEN" --relogin

# Prepare data
train_files=datasets/aitrics/train.parquet
test_files="['datasets/aitrics/test.parquet']"
# Check train file
if [ ! -f "$train_files" ]; then
    python examples/data_preprocess/aitrics_dataset.py
fi

# Set exp name and checkpoint
EXP_NAME="Qwen3-8B-Base-Weighted-SFT_sqrt-weighted-grpo_8k"
RESUME_IDX=0
STORAGE_DIR="ckpts"
# if [ ! -d "$STORAGE_DIR" ]; then
#     STORAGE_DIR="$HOME/long_workspace/mount24"
# fi
CHECKPOINTS_DIR="$STORAGE_DIR/aitrics/$EXP_NAME"
echo "Checkpoints dir: $CHECKPOINTS_DIR"

max_prompt_length=$((1024 * 4))
max_response_length=$((1024 * 6))

# Mathematically equivalent
use_dynamic_bsz=True
micro_batch_size=null
offload=True

# create log dir
[ ! -d log ] && mkdir -p log

PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="$train_files" \
    data.val_files="$test_files" \
    data.truncation='left' \
    data.train_batch_size=512 \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=ChuGyouk/AITRICS-Qwen3-8B-Base-Weighted-SFT-2epoch \
    actor_rollout_ref.model.use_fused_kernels=False \
    actor_rollout_ref.actor.optim.lr=3e-6 \
    actor_rollout_ref.actor.optim.warmup_style=cosine \
    actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${micro_batch_size} \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${micro_batch_size} \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${micro_batch_size} \
    actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$((1 * (max_prompt_length + max_response_length))) \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$((1 * (max_prompt_length + max_response_length))) \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$((1 * (max_prompt_length + max_response_length))) \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=${offload} \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${offload} \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.85 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.ref.fsdp_config.param_offload=${offload} \
    actor_rollout_ref.rollout.val_kwargs.n=8 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.8 \
    actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=8 \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.model.lora_alpha=32 \
    actor_rollout_ref.rollout.load_format="safetensors" \
    actor_rollout_ref.model.target_modules=all-linear \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=8 \
    actor_rollout_ref.model.use_shm=True \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.rollout.enforce_eager=False \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.val_before_train=True \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.logger=['console','wandb'] \
    trainer.project_name=aitrics-imbalanced-classification \
    trainer.experiment_name=$EXP_NAME \
    trainer.default_local_dir=$CHECKPOINTS_DIR \
    trainer.save_freq=112 \
    trainer.test_freq=32 \
    trainer.total_epochs=4 2>&1 | tee "log/zvp_${EXP_NAME}_${RESUME_IDX}.log"
