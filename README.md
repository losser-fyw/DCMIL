# DCMIL

DCMIL 是基于 [ACMIL（Attention-Challenging Multiple Instance Learning）]的 WSI 分类实验工程。

## 项目结构

```text
DCMIL/
├── train.py                         # 训练、逐轮验证与测试入口
├── architecture/
│   ├── acmil_ga_improved.py         # 两个模块及 ACMIL_GA_Improved
│   ├── transformer.py               # 原 ACMIL_GA / ACMIL_MHA
│   └── ...                          # 注意力和降维依赖
├── config/                          # CK16、BRACS × 两类预提取特征配置文件
├── datasets/datasets.py             # 原 HDF5 数据读取逻辑
└── requirements.txt
```

## 环境

建议在 Windows PowerShell 中使用 Python 3.9 和已有的 `pytorch` Conda 环境。`requirements.txt` 记录本项目实际使用过的包版本；GPU 训练前请安装与本机 CUDA 驱动匹配的 PyTorch。下面的安装命令不会下载预提取特征。

```powershell
conda activate pytorch
cd D:\BRCAS\DCMIL
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

若需新建环境，可先运行 `conda create -n dcmil python=3.9 -y`，激活后安装适合本机 CUDA 的 PyTorch，再运行 `python -m pip install -r requirements.txt`。CPU 也能执行单元测试，但完整训练建议使用 GPU。

## 特征和划分

在仓库根目录运行命令。默认配置使用以下相对路径；也可直接把四个 YAML 中的 `data_dir` 改为自己的**特征所在目录**，例如 `D:/BRCAS/camelyne` 或 `D:/BRCAS/bracs`。`data_dir` 是目录，不是 `.h5` 文件路径。训练脚本会按 `pretrain` 拼出 `patch_feats_pretrain_<pretrain>.h5`。

```text
data/
├── ck16/
│   ├── patch_feats_pretrain_natural_supervised.h5
│   └── patch_feats_pretrain_medical_ssl.h5
└── bracs/
    ├── patch_feats_pretrain_natural_supervised.h5
    └── patch_feats_pretrain_medical_ssl.h5
```

## 训练

以下命令为 **两个模块联合启用** 的四组实验。默认训练 100 轮，Bag batch size 为 1，五个注意力分支，STKIM 参数为 `n_masked_patch=10`、`mask_drop=0.6`，AdamW 权重衰减为 `1e-5`。PowerShell 中指定 GPU 可先执行 `$env:CUDA_VISIBLE_DEVICES="0"`；不指定时 PyTorch 使用可见的默认设备。

```powershell
# CK16 + ResNet18
python train.py --config config/ck16_natural_supervised.yml --pretrain natural_supervised --lr 0.0002 --seed 1 --wandb_mode offline --arch ga --n_token 5 --n_masked_patch 10 --mask_drop 0.6 --branch_adapter --branch_random_mask

# CK16 + medical SSL ViT-S/16
python train.py --config config/ck16_medical_ssl.yml --pretrain medical_ssl --lr 0.0001 --seed 1 --wandb_mode offline --arch ga --n_token 5 --n_masked_patch 10 --mask_drop 0.6 --branch_adapter --branch_random_mask

# BRACS + ResNet18
python train.py --config config/bracs_natural_supervised.yml --pretrain natural_supervised --lr 0.0002 --seed 1 --wandb_mode offline --arch ga --n_token 5 --n_masked_patch 10 --mask_drop 0.6 --branch_adapter --branch_random_mask

# BRACS + medical SSL ViT-S/16
python train.py --config config/bracs_medical_ssl.yml --pretrain medical_ssl --lr 0.0001 --seed 1 --wandb_mode offline --arch ga --n_token 5 --n_masked_patch 10 --mask_drop 0.6 --branch_adapter --branch_random_mask
```


## 来源与许可

本工程从 ACMIL改进而来。原论文：Y. Zhang *et al.*, “Attention-Challenging Multiple Instance Learning for Whole Slide Image Classification,” ECCV 2024，[arXiv:2311.07125](https://arxiv.org/abs/2311.07125)。
