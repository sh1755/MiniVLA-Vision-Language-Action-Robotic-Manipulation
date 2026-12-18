# MiniVLA: Vision–Language–Action Framework for Robotic Manipulation

**Building a lightweight VLA model from scratch using imitation learning and embodied AI.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?logo=pytorch&logoColor=white)
![Simulation](https://img.shields.io/badge/PyBullet-Simulation-2563EB)
![Learning](https://img.shields.io/badge/Behaviour_Cloning-Imitation_Learning-15803D)

MiniVLA is a compact, end-to-end robotic manipulation framework that learns to grasp a named coloured cube from demonstrations. It combines wrist-camera images, natural-language instructions and robot proprioception to predict Cartesian movements and gripper commands in a closed loop.

The current implementation uses a simulated seven-axis Franka Panda in PyBullet. Hardware interfaces for a physical Panda and Intel RealSense D435i are included, but real-robot execution is not yet validated. No pretrained vision–language model or ROS 2 installation is required.

## 1. System workflow

```mermaid
flowchart TD
    A["Configure PyBullet and wrist camera"] --> B["Check software and camera"]
    B --> C["Collect expert demonstrations"]
    C --> D["Preprocess images, states and actions"]
    D --> E["Split by demonstration: train and validation"]
    E --> F["Train MiniVLA using behaviour cloning"]
    F --> G["Save policy.pt and training history"]
    G --> H["Closed-loop simulation evaluation"]
    H --> I["Task success, control steps and logs"]
    I --> J{"Performance adequate?"}
    J -->|No| K["Collect diverse demonstrations and retrain"]
    K --> C
    J -->|Yes| L["Evaluate unseen layouts and language"]
    L --> M["Future: separately validated real-robot pipeline"]
    classDef data fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef model fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    classDef eval fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef future fill:#fef3c7,stroke:#d97706,color:#78350f
    class A,B,C,D,E,K data
    class F,G model
    class H,I,J,L eval
    class M future
```

## 2. MiniVLA architecture

```mermaid
flowchart TD
    I["Wrist RGB image: 64 × 64 × 3"] --> V["CNN with XY coordinate channels"]
    T["Instruction: pick up the blue cube"] --> TK["Tokenizer: maximum 8 tokens"]
    TK --> EM["Word embedding: 32 dimensions"]
    EM --> GR["GRU: 64 dimensions"]
    GR --> FL["FiLM language conditioning"]
    FL --> V
    V --> VF["Visual features: 128 dimensions"]
    S["Robot state: x, y, z, gripper width"] --> SE["State MLP: 32 dimensions"]
    VF --> F["Concatenate: 224 dimensions"]
    GR --> F
    SE --> F
    F --> M["MLP: 256 → 256 → 4"]
    M --> P["Translation: Δx, Δy, Δz"]
    M --> G["Gripper logit → sigmoid"]
    P --> C["Workspace and target limits"]
    G --> C
    C --> R["PyBullet robot and gripper"]
    R -->|Next observation| I
    R -->|Next state| S
    classDef vision fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef lang fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    classDef state fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef action fill:#dcfce7,stroke:#16a34a,color:#14532d
    class I,V,VF vision
    class T,TK,EM,GR,FL lang
    class S,SE state
    class F,M,P,G,C,R action
```

| Modality | Representation | Network |
|---|---|---|
| Vision | RGB wrist-camera image and XY coordinates | Three convolutional blocks, FiLM conditioning |
| Language | Tokenised instruction | Word embedding and GRU |
| Proprioception | Cartesian position and normalised gripper width | MLP |
| Action | Three normalised translation components and gripper logit | Multimodal MLP |

The model learns language-conditioned visual features rather than directly using simulator object coordinates at inference time. The simulator's target colour is used by the success-check logic.

## 3. Dataset collection and preprocessing

The simulated expert generates feedback-controlled trajectories towards red, green and blue cubes. Cube positions and orientations are randomised between episodes. Aim for **120 balanced demonstrations (40 per colour)**.

Each `data/demo_XXXX.npz` file contains images, robot states, actions, instruction, target colour and teleoperation mode.

```mermaid
flowchart LR
    A["Camera frames"] --> B["Crop or centre-square"]
    B --> C["Resize 64 × 64 and convert BGR to RGB"]
    D["Robot states over time"] --> E["Next-position difference and gripper label"]
    C --> F["Synchronised demonstration"]
    E --> F
    G["Language instruction"] --> F
    F --> H["Remove stationary frames except near grip changes"]
    H --> I["Compressed NPZ dataset"]
    I --> J["Episode-level train/validation split"]
```

Images are normalised to [0, 1] during training and inference. Training augmentation includes brightness changes, colour casts, pixel translations and small position noise. Translation labels are normalised by the configured maximum step (0.015 m) and clipped to [-1, 1].

## 4. Training pipeline

```mermaid
flowchart TD
    A["Load demonstration dataset"] --> B["Prepare batches and augment training images"]
    B --> C["Forward pass: MiniVLA"]
    C --> D["Translation MSE loss"]
    C --> E["Gripper weighted binary cross-entropy"]
    D --> F["Total loss = MSE + 0.5 × BCE"]
    E --> F
    F --> G["Backpropagation and AdamW update"]
    G --> H["Validate on held-out demonstrations"]
    H --> I{"Last epoch?"}
    I -->|No| B
    I -->|Yes| J["Save final checkpoint and history"]
```

| Hyperparameter | Value |
|---|---|
| Learning method | Supervised behaviour cloning |
| Epochs | 30 (default) |
| Batch size | 64 |
| Optimiser | AdamW |
| Initial learning rate | 0.001 |
| Weight decay | 0.0001 |
| Scheduler | Cosine annealing |
| Validation split | Approximately 1/8 of demonstrations, by episode |
| Loss | Translation MSE + 0.5 × weighted gripper BCE |

### Measured training curves

![Training loss, gripper accuracy and image dependency over 30 epochs](assets/training-curves.svg)

Source: [policy_history.json](policy_history.json). The plotted values are the actual repository training history.

| Metric | Epoch 1 | Epoch 30 |
|---|---:|---:|
| Training loss | 0.191250 | 0.001209 |
| Validation loss | 0.099171 | 0.002031 |
| Gripper classification accuracy | 99.67% | 100.00% |
| Image dependency | 0.321267 | 0.574097 |

The image-dependency metric measures mean absolute change in predicted translation when validation images are shuffled; it is not a classification accuracy. Gripper accuracy is measured on validation samples, not whole grasping episodes. The script saves the final epoch checkpoint, rather than automatically selecting the epoch with lowest validation loss.

## 5. Closed-loop inference

```mermaid
flowchart TD
    A["Select target and reset simulated workspace"] --> B["Capture wrist image and robot state"]
    B --> C["Predict action conditioned on instruction"]
    C --> D["Limit movement and apply workspace bounds"]
    D --> E["Update Cartesian target and gripper"]
    E --> F["Advance physics simulation"]
    F --> G{"Requested cube lifted?"}
    G -->|Yes| H["Success"]
    G -->|No| I{"Step limit exceeded?"}
    I -->|No| B
    I -->|Yes| J["Failure"]
    H --> K["Append run_results.csv"]
    J --> K
```

The configured nominal control rate is 10 Hz. The simulator checks that only the requested cube is lifted above 0.10 m, with the end-effector above 0.20 m. The current runner marks an unsuccessful episode as failed at 101 prediction steps. Actual wall-clock execution time depends on the computer.

## 6. Simulation evaluation

The following results were observed in a 30-episode balanced automatic evaluation reported by the project author, using familiar instruction templates and the corrected target-colour evaluation.

| Target | Successful trials | Total | Success rate |
|---|---:|---:|---:|
| Red | 10 | 10 | 100% |
| Green | 10 | 10 | 100% |
| Blue | 10 | 10 | 100% |
| **Overall** | **30** | **30** | **100%** |

29 successful episodes took 41 prediction steps and one took 43, giving a mean of **41.07 steps**. These results apply only to this simulation experiment; they do not establish robustness to new instructions, independent random seeds or real hardware.

Longer, unfamiliar instructions such as “Can you please lift the blue cube for me?” produced mixed outcomes in preliminary tests. Language generalisation remains an open research task: the tokenizer has a small training vocabulary and truncates instructions to eight tokens.

## 7. Installation and running

Recommended: Ubuntu 22.04 and Python 3.10. Clone the repository and create a virtual environment:

```bash
git clone https://github.com/sh1755/MiniVLA-Vision-Language-Action-Robotic-Manipulation.git
cd MiniVLA-Vision-Language-Action-Robotic-Manipulation
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install numpy torch opencv-python pybullet
```

### Generate data and train from scratch

```bash
python 0_check_setup.py --fake
python 2_record_demos.py --fake --auto 120
python 5_view_data.py
python 3_train.py --epochs 30
```

The recording command adds new demonstrations to the existing data directory; use a separate dataset for a fresh experiment. Training updates the workspace in `config.json`.

### Run the trained policy

```bash
# Interactive simulation
python 4_run_policy.py --fake

# Language-conditioned manipulation
python 4_run_policy.py --fake --instruction "grab the blue block"

# Balanced automatic evaluation
python 4_run_policy.py --fake --auto 30

# Fixed-instruction evaluation
python 4_run_policy.py --fake --auto 10 --instruction "lift the green cube"
```

In interactive mode, focus the wrist-camera window. Press 1, 2 or 3 to select the target colour, Space to start, F to mark failure, and Q or Escape to stop. The S key manually marks success in interactive mode; use automatic evaluation for objective benchmark results. The updated runner displays the wrist-camera feed during evaluation and appends episode outcomes to `run_results.csv`.

## 8. Repository structure

| File | Function |
|---|---|
| `0_check_setup.py` | Environment and hardware checks |
| `1_setup.py` | Home pose and camera setup |
| `2_record_demos.py` | Demonstration recording |
| `3_train.py` | Behaviour cloning and training diagnostics |
| `4_run_policy.py` | Simulation inference and automatic evaluation |
| `5_view_data.py` | Dataset inspection |
| `model.py` | MiniVLA network and tokenizer |
| `common.py` | Camera, robot interfaces and preprocessing |
| `fake_hw.py`, `fake_sim.py` | PyBullet simulation and expert |
| `config.json` | Experiment settings and workspace |
| `policy_history.json` | Measured training metrics |
| `run_results.csv` | Episode results (appended across runs) |

## 9. Real-world deployment: future work

The repository includes a hardware interface for a Franka Panda with a wrist-mounted Intel RealSense D435i camera. Physical testing requires a compatible panda-py/libfranka version, an approved laboratory safety procedure, hardware-specific workspace and home-pose configuration, and separate real-robot demonstrations.

**The current policy runner is intentionally simulation-only and rejects execution without `--fake`.** Do not remove this guard to attempt hardware operation. The original hardware runner requires review: its nominal dry-run mode invokes a home movement before prediction. Software movement limits do not replace the robot's safety-rated functions. Real-world performance is not yet established.

## 10. Research directions

- Language generalisation on held-out instruction templates.
- Independent random seeds and novel object layouts.
- Vision and language ablation studies.
- Multi-object grasping and pick-and-place tasks.
- Separately validated simulation-to-real experiments.


## Real-robot research update — December 2026

A separate five-cube experimental implementation has been developed locally for the physical Franka Panda. The lab setup uses a Logitech RGB camera and a persistent libfranka feedback bridge. Real demonstration capture, offline training and read-only live policy prediction have been demonstrated. The latest lab scripts and checkpoints are not yet included in this repository.

| Preliminary black-cube experiment | Result |
|---|---:|
| Real demonstrations recorded (all colours) | 6 (2,398 samples) |
| Black-cube demonstrations used | 5 (1,850 samples) |
| Training / validation | 4 / 1 demonstrations |
| Best validation epoch | 3 of 30 |
| Best validation loss | 0.3136 |
| Held-out validation replay XYZ MAE | 1.285 / 2.358 / 1.499 mm |
| Held-out validation replay gripper agreement | 59.09% |

The recorded trial uses 64 × 64 RGB images. The real checkpoint has shown overfitting, and the grasp-confirmation workflow is still being investigated. These are preliminary validation-replay metrics, not independent testing or real autonomous manipulation success. Physical policy predictions were displayed in read-only mode. The simulation runner remains simulation-only; no real autonomous deployment is claimed.
