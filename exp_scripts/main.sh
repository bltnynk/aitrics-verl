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
train_files=datasets/math/train.parquet
test_files="['datasets/math/test.parquet']"
# Check train file
if [ ! -f "$train_files" ]; then
    python examples/data_preprocess/math_dataset.py
fi

for file in $(echo "$test_files" | tr -d "[]'," ); do
    if [ ! -f "$file" ]; then
        python examples/data_preprocess/math_dataset.py
        break
    fi
done

# Set exp name and checkpoint
EXP_NAME="math_grpo_Qwen3-1.7B-Base_debug"
RESUME_IDX=0
STORAGE_DIR="/mnt/sdb/long_workspace"
if [ ! -d "$STORAGE_DIR" ]; then
    STORAGE_DIR="$HOME/long_workspace/mount24"
fi
CHECKPOINTS_DIR="$STORAGE_DIR/aitrics/$EXP_NAME"
echo "Checkpoints dir: $CHECKPOINTS_DIR"

max_prompt_length=512
max_response_length=4096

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
    data.train_batch_size=64 \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=Qwen/Qwen3-1.7B-Base \
    actor_rollout_ref.model.use_fused_kernels=False \
    actor_rollout_ref.actor.optim.lr=3e-6 \
    actor_rollout_ref.actor.optim.warmup_style=cosine \
    actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${micro_batch_size} \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${micro_batch_size} \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${micro_batch_size} \
    actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$((2 * (max_prompt_length + max_response_length))) \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$((2 * (max_prompt_length + max_response_length))) \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$((2 * (max_prompt_length + max_response_length))) \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=${offload} \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${offload} \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.ref.fsdp_config.param_offload=${offload} \
    actor_rollout_ref.rollout.val_kwargs.n=8 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.7 \
    actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.val_before_train=True \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.logger=['console','wandb'] \
    trainer.project_name=zero-variance_prompt \
    trainer.experiment_name=$EXP_NAME \
    trainer.default_local_dir=$CHECKPOINTS_DIR \
    trainer.save_freq=14 \
    trainer.test_freq=1 \
    trainer.total_epochs=3 2>&1 | tee "log/zvp_$EXP_NAME_$RESUME_IDX.log"
