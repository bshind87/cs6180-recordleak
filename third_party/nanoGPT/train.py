"""
This training script can be run both on a single gpu in debug mode,
and also in a larger training run with distributed data parallel (ddp).

To run on a single GPU, example:
$ python train.py --batch_size=32 --compile=False

To run with DDP on 4 gpus on 1 node, example:
$ torchrun --standalone --nproc_per_node=4 train.py

To run with DDP on 4 gpus across 2 nodes, example:
- Run on the first (master) node with example IP 123.456.123.456:
$ torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 --master_addr=123.456.123.456 --master_port=1234 train.py
- Run on the worker node:
$ torchrun --nproc_per_node=8 --nnodes=2 --node_rank=1 --master_addr=123.456.123.456 --master_port=1234 train.py
(If your cluster does not have Infiniband interconnect prepend NCCL_IB_DISABLE=1)

recordleak (D-006, D-025, D-027, D-037): single GPU only, one run per TOML file.
$ python third_party/nanoGPT/train.py --run_config=<run.toml>
Changed from upstream: data loading (recordleak.train.loader), the learning-rate schedule
(warmup-stable-decay), checkpoints (one resume checkpoint, fp16 evaluation checkpoints, the
TRAIN_DONE marker), deterministic mode, and the occurrence and loss logs. The model and the
optimizer are upstream's, unchanged.
"""

import os
import sys
import time
import math
import pickle
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

from model import GPTConfig, GPT
from recordleak.train.runconfig import (build_loader, evaluation_steps, load_run, require_hard_kill_semantics,
                                        test_kill_point, KILL_TEST_FAILED, StepPacer)
from recordleak.train.schedule import wsd_lr
from recordleak.train.state import (FINAL_FP16, TRAIN_DONE, check_gpu_class, check_pair_code, this_process_code, eval_ckpt_path, file_sha256, load_resume,
                                    merge_job_rows, save_fp16, save_resume, set_rng_state, state_sha256, write_job_row,
                                    write_marker)
from recordleak.train.steplog import OccurrenceLog, LossLog

# -----------------------------------------------------------------------------
# default config values designed to train a gpt2 (124M) on OpenWebText
# I/O
out_dir = 'out'
eval_interval = 2000
log_interval = 1
eval_iters = 200
eval_only = False # if True, script exits right after the first eval
always_save_checkpoint = True # if True, always save a checkpoint after each eval
init_from = 'scratch' # 'scratch' or 'resume' or 'gpt2*'
# wandb logging
wandb_log = False # disabled by default
wandb_project = 'owt'
wandb_run_name = 'gpt2' # 'run' + str(time.time())
# data
dataset = 'openwebtext'
gradient_accumulation_steps = 5 * 8 # used to simulate larger batch sizes
batch_size = 12 # if gradient_accumulation_steps > 1, this is the micro-batch size
block_size = 1024
# model
n_layer = 12
n_head = 12
n_embd = 768
dropout = 0.0 # for pretraining 0 is good, for finetuning try 0.1+
bias = False # do we use bias inside LayerNorm and Linear layers?
# adamw optimizer
learning_rate = 6e-4 # max learning rate
max_iters = 600000 # total number of training iterations
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0 # clip gradients at this value, or disable if == 0.0
# learning rate decay settings
decay_lr = True # whether to decay the learning rate
warmup_iters = 2000 # how many steps to warm up for
lr_decay_iters = 600000 # should be ~= max_iters per Chinchilla
min_lr = 6e-5 # minimum learning rate, should be ~= learning_rate/10 per Chinchilla
# DDP settings
backend = 'nccl' # 'nccl', 'gloo', etc.
# system
device = 'cuda' # examples: 'cpu', 'cuda', 'cuda:0', 'cuda:1' etc., or try 'mps' on macbooks
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16' # 'float32', 'bfloat16', or 'float16', the latter will auto implement a GradScaler
compile = True # use PyTorch 2.0 to compile the model to be faster
# recordleak: the run's TOML file; its settings override everything above
run_config = ''
# -----------------------------------------------------------------------------
config_keys = [k for k,v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'configurator.py')).read()) # overrides from command line or config file
assert run_config, "pass --run_config=<path to the run's TOML file>"
spec = load_run(run_config)
globals().update(spec.nanogpt_overrides())
config = {k: globals()[k] for k in config_keys} # will be useful for logging
# -----------------------------------------------------------------------------

# various inits, derived attributes, I/O setup
ddp = int(os.environ.get('RANK', -1)) != -1 # is this a ddp run?
assert not ddp, "recordleak runs are single-GPU"
# if not ddp, we are running on a single gpu, and one process
master_process = True
seed_offset = 0
ddp_world_size = 1
tokens_per_iter = gradient_accumulation_steps * ddp_world_size * batch_size * block_size
print(f"tokens per iteration will be: {tokens_per_iter:,}")

run_dir = spec.run_dir
require_hard_kill_semantics()
if (run_dir / KILL_TEST_FAILED).exists():
    sys.exit(f"{run_dir / KILL_TEST_FAILED} exists: this run's kill test failed. Move {run_dir} aside and resubmit.")
if (run_dir / TRAIN_DONE).exists():
    print(f"{run_dir / TRAIN_DONE} exists: training is complete")
    sys.exit(0)
# recordleak: a core run's job refuses to start if it would make its pair mix code (D-053)
check_pair_code(spec, run_config, this_process_code())
os.makedirs(out_dir, exist_ok=True)
# recordleak: the run's own config and a manifest beside its outputs, for the durable copy (copy_list.txt)
if not (run_dir / 'config.toml').exists():
    write_marker(run_dir / 'run_manifest.json', {
        'run_id': spec.run_id, 'run_config': str(Path(run_config).resolve()),
        'torch': torch.__version__, 'cuda_runtime': torch.version.cuda, 'numpy': np.__version__,
        'commit': os.popen('git -C "%s" rev-parse HEAD 2>/dev/null' % Path(__file__).resolve().parent).read().strip(),
    })
    (run_dir / 'config.toml').write_bytes(Path(run_config).read_bytes())
if spec.deterministic:
    # D-037. cuBLAS reads this when its first handle is created, so it must be set before any CUDA work.
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
torch.manual_seed(spec.seed + seed_offset)
torch.backends.cuda.matmul.allow_tf32 = True # allow tf32 on matmul
torch.backends.cudnn.allow_tf32 = True # allow tf32 on cudnn
device_type = 'cuda' if 'cuda' in device else 'cpu' # for later use in torch.autocast
# note: float16 data type will automatically use a GradScaler
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)
if device_type == 'cuda':
    # recordleak: the GPU class the run config asks for, however the job was submitted (D-036)
    _props = torch.cuda.get_device_properties(0)
    check_gpu_class(spec, _props.name, _props.total_memory // 2**20)

# recordleak: every window once, in the seed's order; the batch for a step depends only on the step
loader = build_loader(spec)
max_iters = loader.n_steps
eval_steps = set(evaluation_steps(spec, max_iters))
assert all(0 < s <= max_iters for s in eval_steps), f"evaluation steps must lie in 1..{max_iters}"
def get_batch(step):
    x, y, occurrences = loader.batch(step)
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    if device_type == 'cuda':
        # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y, occurrences

# init these up here, can override if init_from='resume' (i.e. from a checkpoint)
iter_num = 0

# model init
model_args = dict(n_layer=n_layer, n_head=n_head, n_embd=n_embd, block_size=block_size,
                  bias=bias, vocab_size=spec.vocab_size, dropout=dropout) # start with model_args from command line
checkpoint = load_resume(run_dir, device)
init_from = 'resume' if checkpoint is not None else 'scratch'
gptconf = GPTConfig(**model_args)
model = GPT(gptconf)
if init_from == 'resume':
    print(f"Resuming training from {run_dir} at step {checkpoint['next_step']}")
    model.load_state_dict(checkpoint['model'])
    iter_num = checkpoint['next_step']
model.to(device)

# initialize a GradScaler. If enabled=False scaler is a no-op
scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16'))

# optimizer
optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device_type)
if init_from == 'resume':
    optimizer.load_state_dict(checkpoint['optimizer'])
    scaler.load_state_dict(checkpoint['scaler'])
    set_rng_state(checkpoint['rng'])
checkpoint = None # free up memory

# compile the model
if compile:
    print("compiling the model... (takes a ~minute)")
    unoptimized_model = model
    model = torch.compile(model) # requires PyTorch 2.0

# recordleak: occurrence and loss logs. Rows past the resume checkpoint are discarded (invariant test 9).
occurrence_log = OccurrenceLog(run_dir / 'occurrences', spec.run_id)
loss_log = LossLog(run_dir / 'train_loss', spec.run_id)
occurrence_log.resume(iter_num)
loss_log.resume(iter_num)
job = write_job_row(run_dir, spec, start_step=iter_num, last_checkpoint_step=iter_num, tokens_per_sec=None)
pace = StepPacer(spec, start_step=iter_num)  # determinism check only (D-037); a no-op unless kill_pace is set

def get_lr(it):
    return wsd_lr(it, max_iters, learning_rate, min_lr, spec.warmup_frac, spec.decay_start_frac)

def save_resume_checkpoint():
    # Log first, then the checkpoint: a kill between the two leaves only rows that resume discards.
    occurrence_log.commit()
    loss_log.commit()
    test_kill_point('after_log_commit', iter_num)
    save_resume(run_dir, raw_model, optimizer, scaler, iter_num, {'model_args': model_args, 'config': config})
    test_kill_point('after_resume_checkpoint', iter_num)

# training loop
t0 = time.time()
segment_start, segment_start_step = t0, iter_num
last_resume = t0
local_iter_num = 0 # number of iterations in the lifetime of this process
raw_model = model.module if ddp else model # unwrap DDP container if needed
running_mfu = -1.0
while iter_num < max_iters:

    # recordleak: fp16 evaluation checkpoint of the weights after iter_num steps (rewritten identically on resume)
    if iter_num in eval_steps:
        save_fp16(eval_ckpt_path(run_dir, iter_num), raw_model)

    # determine and set the learning rate for this iteration
    lr = get_lr(iter_num) if decay_lr else learning_rate
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    X, Y, occurrences = get_batch(iter_num)
    occurrence_log.add(occurrences)

    # forward backward update, with optional gradient accumulation to simulate larger batch size
    # and using the GradScaler if data type is float16
    step_loss = torch.zeros((), device=device)
    for micro_step in range(gradient_accumulation_steps):
        mb = slice(micro_step * batch_size, (micro_step + 1) * batch_size)
        with ctx:
            logits, loss = model(X[mb], Y[mb])
            loss = loss / gradient_accumulation_steps # scale the loss to account for gradient accumulation
        step_loss += loss.detach()
        # backward pass, with gradient scaling if training in fp16
        scaler.scale(loss).backward()
    # clip the gradient
    if grad_clip != 0.0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    # step the optimizer and scaler if training in fp16
    scaler.step(optimizer)
    scaler.update()
    # flush the gradients as soon as we can, no need for this memory anymore
    optimizer.zero_grad(set_to_none=True)

    # recordleak: the exact mean loss of this step, compared bit for bit by the determinism check (D-037)
    lossf = step_loss.item()
    loss_log.add(iter_num, lossf, lr)

    # timing and logging
    t1 = time.time()
    dt = t1 - t0
    t0 = t1
    if iter_num % log_interval == 0 and master_process:
        if local_iter_num >= 5: # let the training loop settle a bit
            mfu = raw_model.estimate_mfu(batch_size * gradient_accumulation_steps, dt)
            running_mfu = mfu if running_mfu == -1.0 else 0.9*running_mfu + 0.1*mfu
        print(f"iter {iter_num}: loss {lossf:.4f}, lr {lr:.3e}, time {dt*1000:.2f}ms, mfu {running_mfu*100:.2f}%")
    iter_num += 1
    local_iter_num += 1
    test_kill_point('after_step', iter_num)
    pace(iter_num, max_iters)

    # recordleak: resume checkpoint by wall clock (D-027), never at the final step
    due = (iter_num % spec.resume_every_steps == 0) if spec.resume_every_steps else \
        (time.time() - last_resume >= 60 * spec.resume_every_minutes)
    if due and iter_num < max_iters:
        save_resume_checkpoint()
        last_resume = time.time()
        tps = (iter_num - segment_start_step) * tokens_per_iter / max(time.time() - segment_start, 1e-9)
        job = write_job_row(run_dir, spec, start_step=job['start_step'], last_checkpoint_step=iter_num,
                            tokens_per_sec=tps, start_time=job['start_time'])

# recordleak: a kill-paced run (R0k, D-037) must be killed by its time limit before it gets here. A job that
# started at step 0 and reached the end was never killed: the resume path would go untested while the run
# looked finished. Refuse loudly, write no TRAIN_DONE, and block every later job of this run.
if spec.kill_pace and job['start_step'] == 0:
    write_marker(run_dir / KILL_TEST_FAILED, {'run_id': spec.run_id, 'final_step': iter_num,
                                              'reason': 'reached the final step without being killed'})
    sys.exit(f"{spec.run_id} is configured to be killed by its time limit (kill_pace = {spec.kill_pace}) and reached "
             f"step {iter_num} unkilled: the kill test did not happen. Check the [slurm] time in its config.")

# recordleak: training complete. Final weights, final tables, then TRAIN_DONE last (design.md §5).
if iter_num in eval_steps:
    save_fp16(eval_ckpt_path(run_dir, iter_num), raw_model)
save_fp16(run_dir / FINAL_FP16, raw_model)
occurrence_log.commit()
loss_log.commit()
outputs = run_dir / 'outputs'
occurrence_log.write_final(outputs / 'occurrences.parquet')
loss_log.write_final(outputs / 'train_loss.parquet')
tps = (iter_num - segment_start_step) * tokens_per_iter / max(time.time() - segment_start, 1e-9)
write_job_row(run_dir, spec, start_step=job['start_step'], last_checkpoint_step=iter_num, tokens_per_sec=tps,
              start_time=job['start_time'])
merge_job_rows(run_dir, outputs / 'jobs.parquet')
write_marker(run_dir / TRAIN_DONE, {
    'run_id': spec.run_id, 'final_step': iter_num, 'state_sha256': state_sha256(raw_model, optimizer),
    'final_fp16_sha256': file_sha256(run_dir / FINAL_FP16),
    # recordleak: measured, so whether a batch fits in one pass is never assumed
    'peak_gpu_mib': torch.cuda.max_memory_allocated() // 2**20 if device_type == 'cuda' else None,
})
print(f"training complete at step {iter_num}; wrote {run_dir / TRAIN_DONE}")
