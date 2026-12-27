# MV-BMR badminton robot in MuJoCo

This independent reproduction follows a mobile badminton robot from the opponent’s stroke through interception and recovery. Run a rally using projected stereo observations, train the early interception model, or check the published experiment summary with the Python standard library.

[中文说明](#中文说明) · [MuJoCo rally video](rally.mp4)

![Simulated badminton rally with a mobile robot](rally.gif)

How much does observing the shuttle help if we already know how the racket moved? In my simulation study, adding the shuttle state reduced mean planar error from **147.39 cm to 31.61 cm** across three training seeds.

![Mean planar errors in centimeters for shuttle state alone, racket state alone and both together](inputs.svg)

## Run the analysis

From the repository root, use Python 3.9 or newer. The analysis and its two regression tests use only the standard library.

```sh
python analyze.py --check
python -m unittest -q test_results
```

The first command prints the two comparisons and verifies the figure. The tests check the archived means and reject incomplete data. Run `python analyze.py` to regenerate the figure from [early.csv](early.csv), which contains one mean error per training run.

## Run a rally without model weights

Run the following from the repository root using a Python environment with NumPy, MuJoCo and OpenCV. The scene uses a free-moving base with four steerable wheels, a five-axis arm and a procedurally modeled shuttle.

```sh
python -m pip install -r requirements.txt
python -m unittest -q test_results test_mvbmr
python -m mvbmr.rally --mode physics --no-early --shots 1
python -m mvbmr.audit
```

The headless simulator writes a motion recording and event log under `results/`. The audit summarizes robot hits, motion and observation timing in `practice_audit.json` and `practice_shots.csv`. Try `--program allcourt --shots 9 --seed 45` for a longer drill. A missed return can end it early.

The released [simulator](mvbmr/rally.py) projects noisy stereo measurements from a synthetic scene. The [controller](mvbmr/robot.py) gets delayed observations, simulated IMU readings and proprioception. This build excludes the original RGB detector, desktop viewer, remote execution and saved weights. The video illustrates the larger simulation project. Camera, friction and motor settings are estimates.

## Train and compare models

Install PyTorch in the same environment. [train.py](mvbmr/train.py) generates flights, trains the two-branch early predictor and late trajectory MLP, and exports local NumPy weights. [ablate.py](mvbmr/ablate.py) trains comparison models separately. Start with a small test to exercise the code.

```sh
python -m pip install torch
python -m mvbmr.ablate --train 128 --test 32 --epochs 1 --repeats 1
```

To run the full comparisons and train the receiver, use these independent entry points.

```sh
python -m mvbmr.ablate
python -m mvbmr.train
python -m mvbmr.latefit
python -m mvbmr.rally --mode paper --shots 3 --name learned
python -m mvbmr.audit --name learned
```

The ablation writes all runs to `results/ablation.json`. Compare its `early` entries with the archived CSV by model, modalities, augmentation and seed. The separate receiver training uses a different split. The optional late refit replaces the late network in `mvbmr/weights.npz` with a 25-feature version. Run `python -m mvbmr.latefit --narrow` before selecting the learned narrow-camera presets. Model training uses CUDA when available and CPU otherwise. Results can vary by device and library version.

## Experiment

I adapted the early predictor from [Shi et al., MV-BMR, Information Fusion (2025)](https://doi.org/10.1016/j.inffus.2025.103337) for a simulated badminton robot. These are measurements from my reproduction. The generator samples noisy pre-impact shuttle position and velocity, racket velocity and face orientation. The target is the horizontal position where the outgoing shuttle descends through a height of 1.2 m.

- **Split.** Each condition used 5,000 synthetic training flights, 140 epochs and the same 1,000 held-out flights. Whole trajectories stayed in one split. Each run averaged the Euclidean distance in the horizontal plane. The reported standard deviation measures variation across the three seeds.
- **Inputs.** I kept the model fixed, disabled augmentation and zeroed the withheld feature branch after normalization. The full inputs gave the lowest error.
- **Architecture.** With both inputs and the same lateral training augmentation, a plain MLP reached 30.13 cm versus 31.50 cm for the SEPNet reproduction. The larger gain in these trials came from adding the missing observations.

The racket features and shuttle state are synthetic. Evaluating actual sensor noise, image processing latency and physical return rates requires separate experiments.

## 中文说明

我在 MuJoCo 中复现了 MV-BMR 羽毛球机器人的来球预测、移动击球和回中过程。已知球拍运动信息，再加入触拍前的羽毛球位置和速度，能把接球位置估计得更准吗？

预测目标是羽毛球在出拍后下降至 **1.2 米**时的水平位置。按整条轨迹划分 5,000 条训练样本和 1,000 条留出样本，每个条件独立训练三次，每次 140 轮。每次先算留出集上的平均平面距离误差，再跨训练种子求均值和样本标准差。

- **模态消融**　固定网络，关闭数据增强，将缺失模态的标准化特征置零。仅用球拍信息时误差为 147.39 厘米，加入羽毛球状态后降至 31.61 厘米。
- **结构对照**　在双模态输入和相同横向平移增强下，普通 MLP 与复现的 SEPNet 的误差分别为 30.13 和 31.50 厘米。本组实验中，补充观测信息带来的改善更大。

**如何复现**　所有命令均在仓库根目录运行。第一组命令从 24 条训练结果重算统计量、校验图表并运行两项数据测试。第二组命令安装仿真依赖、运行全部回归测试和不依赖权重的单拍对打。无窗口仿真结束后，用 `mvbmr.audit` 检查触拍、运动和观测时序。第三组命令只做小规模流程验证，最后一组才使用完整训练参数。

**代码范围**　公开部分包含 [合成轨迹与训练](mvbmr/train.py)、[消融评测](mvbmr/ablate.py)、[双目感知](mvbmr/perception.py)、[轨迹预测](mvbmr/prediction.py)、[轨迹控制](mvbmr/control.py) 和 [MuJoCo 场景](mvbmr/scene.py)。按上文引用的 MV-BMR 论文思路复现。统计图仅对应独立消融实验的早期预测任务，部署用的训练脚本另有数据划分。

**实验边界**　此版本使用带噪声的几何双目投影，去掉了原项目中的 RGB 检测器、远程运行和桌面播放器。模型权重需要在本地训练生成。相机、摩擦和电机参数均为估计值，视频展示原仿真项目，合成轨迹误差不能用于推断真机接球成功率。
