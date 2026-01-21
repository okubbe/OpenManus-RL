# CLAUDE.md - AI Assistant Guide for OpenManus-RL

This document provides comprehensive guidance for AI assistants (like Claude) working with the OpenManus-RL codebase. It covers the project structure, development workflows, key conventions, and critical considerations.

## Table of Contents

1. [Project Overview](#project-overview)
2. [Codebase Structure](#codebase-structure)
3. [Key Components and Architecture](#key-components-and-architecture)
4. [Development Workflows](#development-workflows)
5. [Code Conventions and Patterns](#code-conventions-and-patterns)
6. [Testing and CI/CD](#testing-and-cicd)
7. [Environment Setup](#environment-setup)
8. [Common Tasks and Commands](#common-tasks-and-commands)
9. [Important Considerations for AI Assistants](#important-considerations-for-ai-assistants)
10. [Resources and References](#resources-and-references)

---

## Project Overview

**OpenManus-RL** is an open-source reinforcement learning framework for training Large Language Model (LLM) agents across diverse environments. It's a collaboration between Ulab-UIUC and MetaGPT, inspired by successful RL tuning approaches in reasoning LLMs like DeepSeek-R1 and QwQ-32B.

### Core Goals

- Enable RL-based agent tuning for LLMs
- Support 14+ diverse agent environments (WebShop, WebArena, ALFWorld, MAZE, Wordle, etc.)
- Provide comprehensive evaluation through AgentBench and AgentGym
- Opensource agent trajectories and trained models

### Key Technologies

- **Verl**: RL framework from Bytedance (PPO, GRPO algorithms)
- **AgentGym**: Multi-environment agent platform (14+ environments)
- **AgentBench**: Evaluation benchmark (8 environments)
- **Ray**: Distributed computing framework
- **VLLM**: Efficient LLM inference
- **PyTorch + FSDP**: Training infrastructure

### Dataset

The project uses **OpenManusRL-Dataset** with 50,793 agent trajectories from:
- AgentInstruct (1,866 trajectories)
- Agent-FLAN (34,442 trajectories)
- AgentTraj-L from AgentGym (14,485 trajectories)

All data follows the **ReAct format** (Reasoning + Acting integration).

---

## Codebase Structure

### Root Directory Layout

```
OpenManus-RL/
├── openmanus_rl/           # Main OpenManus-RL package
│   ├── agentgym/           # AgentGym framework (14+ environments)
│   ├── agentbench/         # AgentBench evaluation framework
│   ├── llm_agent/          # Core agent implementation (OpenManusAgent)
│   └── utils/              # Utility functions (visualization, etc.)
├── verl/                   # Verl RL framework (from Bytedance)
│   ├── trainer/            # Training modules (PPO, SFT, GRPO)
│   ├── workers/            # Distributed workers (Actor, Critic, Rollout, Reward)
│   ├── models/             # Model implementations (LLaMA, Transformers)
│   ├── utils/              # Utilities (reward_score, tracking, etc.)
│   └── protocol.py         # DataProto - core data structure
├── data/                   # Training datasets (per environment)
├── scripts/                # Training and setup scripts
├── docs/                   # Documentation (English & Chinese)
├── test/                   # Unit tests
├── .github/workflows/      # CI/CD pipelines (pytest, ruff, mypy, isort)
├── train_ppo.sh           # Main PPO training script
├── train_grpo.sh          # Main GRPO training script
├── setup.py               # Package setup
├── pyproject.toml         # Project configuration
└── requirements.txt       # Python dependencies
```

### Key Files and Directories

#### Core Implementation Files

- **openmanus_rl/llm_agent/openmanus.py**: OpenManusAgent class - core agent implementation
  - Handles environment interaction and trajectory collection
  - Implements ReAct format reasoning
  - Manages parallel rollout execution
  - Integrates with Verl for RL training

- **verl/protocol.py**: DataProto class - universal data container
  - Wraps TensorDict for batch operations
  - Separates tensor data (`.batch`) from metadata (`.meta_info`)
  - Provides consistent interface across all modules

- **verl/trainer/main_ppo.py**: Main PPO training entry point
- **verl/trainer/ppo/ray_trainer.py**: Ray-based distributed PPO trainer
- **verl/trainer/fsdp_sft_trainer.py**: FSDP-based supervised fine-tuning

#### Configuration Files

- **verl/trainer/config/ppo_trainer.yaml**: Comprehensive PPO configuration
  - Data settings (prompt/response lengths, batch sizes)
  - Actor/Rollout/Ref settings (hybrid engine, FSDP, VLLM)
  - Critic settings (value network)
  - Reward model settings
  - Algorithm parameters (gamma, lambda, GAE, KL penalty)
  - Reward allocation strategies (last_token, uniform_positive, discounted)

- **.pre-commit-config.yaml**: Code quality hooks
  - Ruff (linting), isort (import sorting), prettier (formatting)
  - Trailing whitespace, YAML validation, large file checks

- **pyproject.toml**: Package metadata and dependencies

#### Environment-Specific Directories

Each environment has its own subdirectory under `openmanus_rl/agentgym/`:
- `agentenv-webshop/`, `agentenv-webarena/`, `agentenv-alfworld/`, etc.
- Each contains: `environment.yml`, `setup.sh`, and environment-specific code

---

## Key Components and Architecture

### 1. Data Flow Architecture

```
Training Data (Parquet) → DataProto → OpenManusAgent → Environment Server
                                ↓                              ↓
                          Actor Rollout                   Observations/Rewards
                                ↓                              ↓
                          Trajectories ← ← ← ← ← ← ← ← ← ← ← ←
                                ↓
                    Reward Computation (AgentGym rewards)
                                ↓
                    Advantage Estimation (GAE)
                                ↓
                    Actor Update (PPO) + Critic Update
                                ↓
                          Save Checkpoint
```

### 2. DataProto: Core Data Structure

**Location**: `verl/protocol.py`

DataProto is the universal data container used throughout the framework:

```python
class DataProto:
    batch: TensorDict      # Tensor data (input_ids, attention_mask, rewards, etc.)
    meta_info: dict        # Non-tensor metadata (task_idx, environment info, etc.)
```

**Key Operations**:
- `DataProto.from_dict()`: Create from dictionary
- `DataProto.concat()`: Concatenate multiple DataProtos
- `data[start:end]`: Slice batch
- `data.to(device)`: Move to device

**Usage Pattern**:
```python
data = DataProto.from_dict({
    'input_ids': input_tensor,
    'attention_mask': mask_tensor
})
data.meta_info['task_idx'] = task_indices
```

### 3. OpenManusAgent: Core Agent Implementation

**Location**: `openmanus_rl/llm_agent/openmanus.py`

The agent bridges the RL framework and environment servers.

**Key Components**:

```python
class AgentConfig:
    max_turns: int                    # Maximum conversation turns
    max_prompt_length: int            # Maximum prompt length
    max_response_length: int          # Maximum response length
    env_name: str                     # Environment name
    env_ports: List[int]              # Parallel environment server ports
    env_server_base: str              # Base URL for environment servers
    react_format: bool = True         # Use ReAct format
    rollout_strategy: str = "StandardReAct"
    max_workers: int = 10             # Thread pool size

class OpenManusAgent:
    def run_llm_loop(gen_batch: DataProto) -> DataProto
    def _run_single_rollout(initial_prompt_ids, task_idx) -> Dict
    def _convert_rollout_results_to_dataproto(results, original_batch) -> DataProto
```

**Critical Methods**:

1. **run_llm_loop**: Main entry point for batch rollout
   - Takes DataProto with initial prompts
   - Runs parallel rollouts using ThreadPoolExecutor
   - Collects trajectories and rewards
   - Returns DataProto with complete trajectories

2. **_run_single_rollout**: Single environment interaction
   - Resets environment with task index
   - Runs multi-turn interaction loop
   - Generates responses via actor_rollout_wg
   - Processes responses and executes actions in environment
   - Returns trajectory data

3. **_convert_rollout_results_to_dataproto**: Format conversion
   - Aligns rewards with token sequences
   - Creates token-level reward tensors
   - Handles reward allocation strategies (last_token, uniform_positive, discounted)
   - Concatenates conversation segments

### 4. ReAct Format

All environments use the **ReAct (Reasoning + Acting)** format:

```
Thought: [Agent's reasoning process]
Action: [Tool/function to use]
```bash
[command or action]
```
Observation: [Environment feedback]
...
Answer: [Final answer]
```

**Key Tags**:
- `<think>`: Internal reasoning
- `<action>`: Action to execute
- `<response>`: Response from action
- `<memory>`: Persistent memory
- `<plan>`: Planning steps
- `<answer>`: Final answer

### 5. Environment Server Architecture

Environments run as HTTP servers with RESTful APIs:

**Key Endpoints**:
- `/createEnv`: Initialize environment with task
- `/observation`: Get current observation
- `/step`: Execute action and get next observation
- `/reset`: Reset environment
- `/available_actions`: Get available actions

**Server Launch Pattern**:
```bash
# Multiple parallel servers on different ports
webshop --host 0.0.0.0 --port 36005
webshop --host 0.0.0.0 --port 36006
# ...
```

### 6. Reward Computation

**Location**: `verl/utils/reward_score/agentgym.py`

**Reward Components**:
1. **goal_reward**: Task completion reward (from environment)
2. **length_penalty**: Penalize excessively long responses
3. **format_reward**: Reward for proper ReAct format adherence
4. **KL penalty**: KL divergence from reference policy

**Reward Allocation Strategies**:
- **last_token**: Full reward on last token only
- **uniform_positive**: Distribute reward uniformly across trajectory
- **discounted**: Discounted rewards (gamma-based)

### 7. Distributed Training with Ray

**Worker Groups**:
- **Actor Worker**: Policy updates (FSDP-based)
- **Rollout Worker**: Trajectory generation (VLLM-based)
- **Critic Worker**: Value function estimation
- **Reward Model Worker**: Reward prediction
- **Ref Worker**: Reference policy (KL penalty)

**Coordination**: RayPPOTrainer orchestrates all workers

---

## Development Workflows

### Training Pipeline

#### 1. PPO Training Workflow

```bash
# Main command
bash train_ppo.sh --env_name webshop --num_servers 3 --base_port 36005

# What happens:
# 1. Parse arguments and validate environment name
# 2. Check if dedicated conda environment exists (e.g., agentenv-webshop)
# 3. Launch N parallel environment servers (using setsid for process group management)
# 4. Wait and verify all servers are responsive (using netcat)
# 5. Set up data paths and experiment names
# 6. Run PPO training via: python -m verl.trainer.main_ppo
# 7. Trap cleanup: Kill all server process groups on exit
```

**Key Steps**:

1. **Environment Initialization**: Dedicated conda environment for each AgentGym environment
2. **Server Launch**: Multiple parallel servers for throughput
3. **Data Loading**: Load train/test parquet files
4. **Training Loop**:
   - Generate trajectories via OpenManusAgent
   - Compute rewards from AgentGym
   - Estimate advantages with GAE
   - Update actor policy with PPO
   - Update critic network
   - Validate and save checkpoints
5. **Cleanup**: Graceful shutdown of all servers

#### 2. Supervised Fine-Tuning (SFT) Workflow

```bash
bash scripts/run_sft.sh

# Uses: verl.trainer.fsdp_sft_trainer
# Trains on static trajectories without environment interaction
```

#### 3. GRPO Training Workflow

```bash
bash train_grpo.sh --env_name webshop

# Similar to PPO but uses GRPO algorithm
# Uses KL loss for optimization
```

### Data Generation Workflow

```bash
# Generate training data for specific environment
cd data/
python generate_train_agentgym_all.py --env_name webshop

# Generates: data/webshop/train.parquet and data/webshop/test.parquet
```

### Environment Setup Workflow

```bash
# Example: WebShop environment
cd openmanus_rl/agentgym/agentenv-webshop
conda env create -n agentenv-webshop -f environment.yml
conda activate agentenv-webshop
bash setup.sh

# Launch server
webshop --port 36001
```

### Evaluation Workflow

```bash
# Evaluate trained model
python -m verl.trainer.main_eval \
    --config-name generation \
    --config-path config \
    actor_rollout_ref.model.path=/path/to/checkpoint \
    data.env_name=webshop
```

---

## Code Conventions and Patterns

### 1. Naming Conventions

- **Files**: snake_case (e.g., `main_ppo.py`, `ray_trainer.py`)
- **Classes**: PascalCase (e.g., `OpenManusAgent`, `DataProto`, `RayPPOTrainer`)
- **Functions/Methods**: snake_case (e.g., `run_llm_loop`, `compute_gae_advantage_return`)
- **Constants**: ALL_CAPS (e.g., `MAX_PROMPT_LENGTH`, `DEFAULT_BASE_PORT`)
- **Private methods**: Leading underscore (e.g., `_run_single_rollout`)

### 2. Import Organization

Follow isort convention:
```python
# Standard library
import os
import re
from typing import List, Dict, Any

# Third-party
import torch
import numpy as np
from transformers import AutoTokenizer

# Local imports
from verl import DataProto
from openmanus_rl.llm_agent import OpenManusAgent
```

### 3. Type Hints

Use Python 3.9+ type hints throughout:
```python
def run_llm_loop(
    self,
    gen_batch: DataProto,
    output_dir: str = None,
    global_steps: int = 0
) -> DataProto:
    ...
```

### 4. Configuration Management

Use Hydra/OmegaConf for hierarchical configs:
```python
from omegaconf import DictConfig

@hydra.main(config_path="config", config_name="ppo_trainer")
def main(config: DictConfig):
    # Access nested configs
    lr = config.actor_rollout_ref.actor.optim.lr
    ...
```

### 5. Error Handling Pattern

```python
try:
    result = client.step(action)
except Exception as e:
    print(f"[Error] Failed to execute action: {e}")
    traceback.print_exc()
    # Graceful degradation or re-raise
```

### 6. Logging Pattern

```python
# Use print statements for important events
print(f"[Info] Starting training with {num_gpus} GPUs")
print(f"[Server] Launching on {host}:{port}...")
print(f"[Error] Failed to initialize environment")

# Use WandB for metrics tracking
import wandb
wandb.log({"reward": avg_reward, "step": global_step})
```

### 7. Parallel Execution Pattern

```python
from concurrent.futures import ThreadPoolExecutor, as_completed

with ThreadPoolExecutor(max_workers=num_workers) as executor:
    futures = [
        executor.submit(self._run_single_rollout, prompt, idx)
        for idx, prompt in enumerate(prompts)
    ]
    results = [future.result() for future in as_completed(futures)]
```

### 8. Device Management Pattern

```python
# Always check device placement
data = data.to(torch.device(f"cuda:{gpu_id}"))

# Use CUDA_VISIBLE_DEVICES for multi-GPU
export CUDA_VISIBLE_DEVICES=0,1,2,3
```

### 9. Dataclass Configuration Pattern

```python
from dataclasses import dataclass

@dataclass
class AgentConfig:
    # Required fields without defaults
    max_turns: int
    env_name: str

    # Optional fields with defaults
    react_format: bool = True
    max_workers: int = 10
```

### 10. Script Argument Parsing Pattern

```bash
# Use getopts-style argument parsing
while [[ $# -gt 0 ]]; do
    case $1 in
        --env_name)
            ENV_NAME="$2"; shift; shift;;
        --num_servers)
            NUM_SERVERS="$2"; shift; shift;;
        *)
            echo "Unknown option: $1"; usage;;
    esac
done
```

---

## Testing and CI/CD

### Testing Framework

**Test Directory**: `test/`

**Key Test Files**:
- `test/test_openmanus.py`: Unit tests for OpenManusAgent

**Test Pattern**:
```python
import pytest
from openmanus_rl.llm_agent.openmanus import OpenManusAgent

def test_openmanus_action_postprocess():
    # Test action extraction from LLM output
    ...

def test_openmanus_react_prompt_creation():
    # Test ReAct prompt formatting
    ...
```

**Run Tests**:
```bash
# Using pytest
pytest test/

# With poetry
poetry run pytest
```

### CI/CD Pipelines

**GitHub Actions Workflows** (`.github/workflows/`):

1. **pytest.yml**: Run unit tests
   - Triggers: Push to main, PRs to main
   - Python version: 3.10
   - Uses Poetry for dependency management

2. **ruff.yml**: Linting and code style
   - Checks Python code quality
   - Enforces PEP 8 compliance

3. **mypy.yml**: Static type checking
   - Validates type hints
   - Catches type-related bugs

4. **isort.yml**: Import sorting
   - Ensures consistent import ordering

5. **codespell.yml**: Spell checking
   - Catches typos in code and docs

### Pre-commit Hooks

**Setup**:
```bash
pip install pre-commit
pre-commit install
```

**Hooks**:
- Trailing whitespace removal
- End-of-file fixer
- YAML validation
- Large file checks
- Prettier (HTML formatting)
- Ruff (linting with auto-fix)
- isort (import sorting)
- nbstripout (Jupyter notebook cleaning)

---

## Environment Setup

### Base Environment Setup

```bash
# Create base conda environment
conda create -n openmanus-rl python=3.10 -y
conda activate openmanus-rl

# Install PyTorch with CUDA
pip3 install torch torchvision

# Install main package with VLLM
pip install -e .[vllm]

# Install flash attention
pip3 install flash-attn --no-build-isolation

# Install wandb for experiment tracking
pip install wandb
```

### Environment-Specific Setup

Each AgentGym environment requires its own conda environment:

```bash
# Example: WebShop
cd openmanus_rl/agentgym/agentenv-webshop
conda env create -n agentenv-webshop -f environment.yml
conda activate agentenv-webshop
bash setup.sh
```

**Supported Environments**:
- `agentenv-webshop`
- `agentenv-webarena`
- `agentenv-alfworld`
- `agentenv-lmrlgym` (MAZE, Wordle)
- `agentenv-sqlgym` (SQL/BIRD)
- `agentenv-tool` (Weather, Movie, Academia, TODO, Sheet)

### Environment Variables

```bash
# Key environment variables
export CUDA_VISIBLE_DEVICES=0,1,2,3        # GPU selection
export BASE_MODEL=/path/to/model           # Base model path
export VLLM_ATTENTION_BACKEND=XFORMERS    # VLLM backend
export PYTHONPATH="./openmanus_rl/agentgym/agentenv:${PYTHONPATH}"
```

---

## Common Tasks and Commands

### 1. Train a Model with PPO

```bash
# Basic training
bash train_ppo.sh --env_name webshop

# With multiple servers
bash train_ppo.sh --env_name webshop --num_servers 5 --base_port 36005

# Custom data directory
bash train_ppo.sh --env_name maze --data_dir ./custom_data/maze

# Custom experiment name
bash train_ppo.sh --env_name wordle --exp_name_suffix "_v2"
```

### 2. Train with GRPO

```bash
bash train_grpo.sh --env_name webshop --num_servers 3
```

### 3. Run Supervised Fine-Tuning

```bash
bash scripts/run_sft.sh
```

### 4. Generate Training Data

```bash
cd data/
python generate_train_agentgym_all.py --env_name webshop
```

### 5. Launch Environment Server Manually

```bash
# Activate environment-specific conda env
conda activate agentenv-webshop

# Launch server
webshop --host 0.0.0.0 --port 36005
```

### 6. Run Evaluation

```bash
python -m verl.trainer.main_eval \
    --config-name generation \
    --config-path config \
    actor_rollout_ref.model.path=/path/to/checkpoint \
    data.val_files=./data/webshop/test.parquet
```

### 7. Visualize Trajectories

```python
from openmanus_rl.utils.visualization import visualize_trajectory

visualize_trajectory(
    trajectory_data,
    output_dir="./visualizations",
    global_steps=0
)
```

### 8. Check Training Progress

```bash
# View trainer logs
tail -f logs/OpenManus-rl-ppo-Qwen2.5-3B-webshop.log

# View server logs
tail -f logs/agentenv-webshop_server_36005.log

# Check WandB dashboard
# Visit: https://wandb.ai/your-project/OpenManus-rl
```

### 9. Resume from Checkpoint

```bash
# Modify train_ppo.sh to include:
# actor_rollout_ref.model.path=/path/to/checkpoint
bash train_ppo.sh --env_name webshop
```

### 10. Run Pre-commit Checks

```bash
# Run all pre-commit hooks
pre-commit run --all-files

# Run specific hook
pre-commit run ruff --all-files
```

---

## Important Considerations for AI Assistants

### 1. Understanding the Two-Repository Structure

OpenManus-RL integrates two frameworks:
- **Verl**: The RL training framework (from Bytedance)
- **AgentGym**: The environment platform

**When modifying code**:
- Changes to RL algorithms → `verl/` directory
- Changes to environments → `openmanus_rl/agentgym/` directory
- Changes to agent logic → `openmanus_rl/llm_agent/` directory

### 2. DataProto is Central

Almost all data flow uses `DataProto`. When:
- Reading data: Expect DataProto input
- Returning data: Wrap in DataProto
- Passing between modules: Use DataProto

**Key Pattern**:
```python
# Input
batch: DataProto = ...

# Access tensors
input_ids = batch.batch['input_ids']

# Access metadata
task_idx = batch.meta_info['task_idx']

# Return
return DataProto.from_dict({...})
```

### 3. Multi-Server Architecture

Training uses **multiple parallel environment servers**:
- Each server handles different tasks
- Agents distribute work across servers
- Servers run in separate process groups

**When debugging**:
- Check all server logs: `logs/agentenv-*_server_*.log`
- Ensure all servers are responsive
- Monitor port availability

### 4. ReAct Format is Mandatory

All environments expect **ReAct format**:
```
Thought: [reasoning]
Action: [tool name]
```language
[code/command]
```
Observation: [result]
```

**When generating prompts or responses**:
- Always include proper tags
- Follow the Thought → Action → Observation cycle
- Use code blocks for actions

### 5. Reward Allocation Matters

Different reward allocation strategies affect training:
- **last_token**: Sparse reward signal (more challenging)
- **uniform_positive**: Dense reward signal (easier to learn)
- **discounted**: Temporal credit assignment

**When modifying rewards**:
- Check `algorithm.reward_allocation` in config
- Implement allocation in `_convert_rollout_results_to_dataproto`
- Test with different strategies

### 6. Environment-Specific Conda Environments

Each AgentGym environment needs its own conda environment:
- Different Python versions
- Different dependency versions
- Isolated to prevent conflicts

**Before making changes**:
- Identify which environment you're working with
- Activate the correct conda environment
- Check `environment.yml` for dependencies

### 7. FSDP and Distributed Training

The framework uses **FSDP (Fully Sharded Data Parallel)**:
- Models are sharded across GPUs
- Optimizer states are offloaded
- Gradients are offloaded

**When modifying training code**:
- Respect FSDP sharding boundaries
- Avoid gathering full model unless necessary
- Check `fsdp_config` parameters

### 8. VLLM for Inference

Rollout uses **VLLM for efficient inference**:
- Separate from training engine
- Handles generation in parallel
- Memory is managed separately

**Key settings**:
- `gpu_memory_utilization`: Control VLLM memory usage
- `tensor_model_parallel_size`: Model parallelism
- `max_response_length`: Generation limits

### 9. Hydra Configuration System

Training uses **Hydra for configuration**:
- YAML-based hierarchical configs
- Command-line overrides with dot notation
- List overrides with bracket syntax

**When modifying configs**:
```bash
# Override nested value
trainer.total_epochs=20

# Override list
data.env_ports=[36005,36006,36007]

# Add new parameter
+trainer.new_param=value
```

### 10. Process Group Management

The training script uses **process groups** for server management:
- `setsid` creates new process groups
- Cleanup via `kill -- -$PGID`
- Trap handlers ensure cleanup on exit

**When debugging server issues**:
```bash
# Find process group
ps aux | grep webshop

# Kill process group
kill -- -<PGID>
```

### 11. Path Management

The codebase uses **multiple path types**:
- Absolute paths for models and checkpoints
- Relative paths for data files
- Environment-specific paths in configs

**When handling paths**:
```python
# Prefer absolute paths
model_path = os.path.abspath(model_path)

# Check existence before use
if not os.path.exists(data_path):
    raise FileNotFoundError(f"Data not found: {data_path}")
```

### 12. Logging and Tracking

Multiple logging mechanisms:
- **Console logs**: Print statements for immediate feedback
- **File logs**: Trainer and server logs in `logs/`
- **WandB**: Metrics and experiment tracking

**When adding logging**:
```python
# Console (with prefix)
print(f"[Info] Starting rollout for task {task_idx}")

# WandB
if logger:
    logger.log({"reward": reward, "step": step})
```

### 13. Tensor Device Management

Pay careful attention to **device placement**:
- Training tensors on CUDA
- Rollout tensors may be on different devices
- Meta tensors for memory efficiency

**Best practices**:
```python
# Check device
assert data.batch['input_ids'].is_cuda

# Move to device
data = data.to(device)

# Handle mixed devices
data = data.cpu() if needed else data
```

### 14. Batch Size Considerations

Multiple batch size concepts:
- `train_batch_size`: Global batch size
- `ppo_micro_batch_size`: Per-GPU micro batch
- `ppo_mini_batch_size`: Mini batch for updates
- `log_prob_micro_batch_size`: Batch for log prob computation

**Relationship**:
```
train_batch_size = ppo_mini_batch_size * gradient_accumulation_steps
ppo_mini_batch_size = ppo_micro_batch_size * num_gpus
```

### 15. Common Pitfalls to Avoid

1. **Don't hardcode paths**: Use config parameters
2. **Don't assume single GPU**: Support multi-GPU setups
3. **Don't skip server health checks**: Wait for servers to be responsive
4. **Don't mix conda environments**: Each environment is isolated
5. **Don't ignore VLLM memory**: Monitor GPU memory usage
6. **Don't forget to convert to DataProto**: Most functions expect DataProto
7. **Don't assume synchronous execution**: Many operations are parallel
8. **Don't modify configs without understanding dependencies**: Configs are interconnected
9. **Don't skip cleanup**: Always clean up servers and processes
10. **Don't ignore token limits**: Respect max_prompt_length and max_response_length

---

## Resources and References

### Documentation

- **Main README**: `README.md` - Project overview and quick start
- **Development Guide**: `docs/DEVELOPMENT_GUIDE_EN.md` - Detailed architecture
- **Evaluation Guide**: `docs/EVALUATION_GUIDE_EN.md` - Evaluation procedures
- **SFT Guide**: `docs/SFT_GUIDE_EN.md` - Supervised fine-tuning guide
- **Training Process**: `docs/README.md` - PPO training loop details
- **Chinese Documentation**: `docs/*_ZH.md` - Chinese versions

### Code Entry Points

- **PPO Training**: `verl/trainer/main_ppo.py`
- **SFT Training**: `verl/trainer/fsdp_sft_trainer.py`
- **OpenManus Agent**: `openmanus_rl/llm_agent/openmanus.py`
- **DataProto**: `verl/protocol.py`
- **Ray Trainer**: `verl/trainer/ppo/ray_trainer.py`
- **Reward Computation**: `verl/utils/reward_score/agentgym.py`

### Training Scripts

- **Main PPO**: `train_ppo.sh` - Primary training script
- **Main GRPO**: `train_grpo.sh` - GRPO training script
- **Qwen2.5-3B PPO**: `scripts/train_ppo_qwen2.5_3B.sh`
- **LLaMA-3.2-3B PPO**: `scripts/train_ppo_meta-lllama-3.2-3B.sh`
- **SFT**: `scripts/run_sft.sh`

### Configuration Files

- **PPO Config**: `verl/trainer/config/ppo_trainer.yaml`
- **SFT Config**: `verl/trainer/config/sft_trainer.yaml`
- **Generation Config**: `verl/trainer/config/generation.yaml`

### External Resources

- **Verl GitHub**: https://github.com/volcengine/verl
- **AgentGym**: https://agentgym.github.io/
- **OpenManus-RL Dataset**: https://huggingface.co/datasets/CharlieDreemur/OpenManus-RL
- **ReAct Paper**: https://react-lm.github.io/
- **DeepSeek-R1**: https://arxiv.org/pdf/2501.12948
- **QwQ-32B**: Reasoning model reference

### Related Papers

1. **RAGEN**: Training Agents by Reinforcing Reasoning
2. **DeepSeek-R1**: Incentivizing Reasoning Capability in LLMs via RL
3. **AgentBench**: Evaluating LLMs as Agents
4. **AgentTuning**: Enabling Generalized Agent Abilities for LLMs
5. **OSWorld**: Benchmarking Multimodal Agents for Open-Ended Tasks

### Community

- **GitHub Issues**: https://github.com/OpenManus/OpenManus-RL/issues
- **Feishu Community**: See `assets/community_group.jpg`
- **Contact**: kunlunz2@illinois.edu

---

## Quick Reference Card

### Most Common Commands

```bash
# Train with PPO
bash train_ppo.sh --env_name webshop --num_servers 3

# Run SFT
bash scripts/run_sft.sh

# Generate data
python data/generate_train_agentgym_all.py --env_name webshop

# Run tests
pytest test/

# Check logs
tail -f logs/OpenManus-rl-ppo-*.log
```

### Most Important Files

1. `train_ppo.sh` - Main training orchestration
2. `openmanus_rl/llm_agent/openmanus.py` - Core agent logic
3. `verl/protocol.py` - Data structure definition
4. `verl/trainer/config/ppo_trainer.yaml` - Configuration
5. `verl/trainer/main_ppo.py` - Training entry point

### Most Important Concepts

1. **DataProto**: Universal data container
2. **ReAct Format**: Reasoning + Acting structure
3. **Multi-Server Architecture**: Parallel environment servers
4. **Reward Allocation**: Token-level reward assignment
5. **FSDP**: Distributed training strategy

---

**Last Updated**: 2026-01-20
**Document Version**: 1.0
**Maintainer**: OpenManus-RL Team
