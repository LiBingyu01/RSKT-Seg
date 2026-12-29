<div align="center">
    
# Exploring Efficient Open-Vocabulary Segmentation in the Remote Sensing
**⭐Accepted to AAAI 2026 Oral⭐**

> [!IMPORTANT]
> 🚀 **News (AAAI 2027):** Check out our follow-up work **[Pi-Seg & GlobalRSOV95K](https://arxiv.org/abs/2604.15652)** (*Perturbation-Regularized Open-Vocabulary Remote Sensing Segmentation with Unified Multi-Domain Evaluation*)! Beyond single-source `OVRSISBench`, we introduce a unified multi-source protocol covering **170K+ images and 122 categories across 10 downstream datasets** — code, weights, and benchmark are available at 👉 **[LiBingyu01/Pi-Seg](https://github.com/LiBingyu01/Pi-Seg)**.

[![Paper](https://img.shields.io/badge/ArXiv-2509.12040-red?style=flat-square)](https://arxiv.org/pdf/2509.12040.pdf) &nbsp;&nbsp;&nbsp;&nbsp;
[![AAAI 2026](https://img.shields.io/badge/AAAI-2026-blue?style=flat-square)](https://ojs.aaai.org/index.php/AAAI/article/view/37521)

[Open-sourced Datasets(baidu disk)](https://pan.baidu.com/s/1eXPwAbXRIecuy0-ZR6u0-Q?pwd=USTC) &nbsp;&nbsp;&nbsp;&nbsp; [Open-sourced Datasets(one drive)](https://1drv.ms/f/c/69a773fee5342110/EnsFZEJptAlHgHmyPUkdoksBN-SUP9JPdu-VC_ePsCLEtg?e=cEX1oC) &nbsp;&nbsp;&nbsp;&nbsp; [Open-sourced Datasets(huggingface)](https://huggingface.co/datasets/kkk2026/OVRSISBenchtest/tree/main)

[Pretrained Weight(baidu disk)](https://pan.baidu.com/s/1xX6TBLAn3Xypsq-IZI3azw?pwd=USTC) &nbsp;&nbsp;&nbsp;&nbsp; 
 &nbsp;&nbsp;&nbsp;&nbsp; [Pretrained Weight(one drive)](https://1drv.ms/f/c/69a773fee5342110/EnsFZEJptAlHgHmyPUkdoksBN-SUP9JPdu-VC_ePsCLEtg?e=cEX1oC)  &nbsp;&nbsp;&nbsp;&nbsp; [Pretrained Weight(huggingface)](https://huggingface.co/kkk2026/RSKT-Seg_ckpt) 

</div>

## 📢 Errata & Revision Notice (arXiv Extended Version)

To ensure accuracy, clarity, and reproducibility, we have audited and updated the arXiv extended version (`arXiv:2509.12040`) to address several inconsistencies and errors present in earlier drafts:

1. **Model Parameter Count (Appendix Table 8, see [Issue #24](https://github.com/LiBingyu01/RSKT-Seg/issues/24)):**
   - The `296.15M` reported in an earlier arXiv appendix omitted part of the active encoder parameters. We have recalculated and updated the active parameter count (excluding the unused RemoteCLIP text encoder) to **`334.62M`** (~`398M` if the full RemoteCLIP checkpoint including its unused text branch is counted). Please refer to this corrected value and counting convention for efficiency comparisons.
2. **Removal of Inconsistent Appendix Per-Class Tables (Earlier arXiv Drafts):**
   - The per-class mIoU tables (iSAID / Vaihingen) in earlier arXiv drafts were inconsistent with the main benchmark results (Table 1) and contained erroneous/unverified entries introduced across earlier manuscript iterations. To avoid misleading comparisons, we have removed those tables in the latest arXiv revision.
3. **Alignment of Ablation Study Results (Table 2 & Table 3):**
   - During manuscript migration across earlier submission versions, overlapping configurations in Table 3 were misaligned with Table 2 due to inconsistent experimental records. In the updated arXiv version, Table 3 has been strictly corrected and aligned with the unmodified Table 2 results (`Base`: `46.42 / 51.51 / 60.23`, `+RS-DINO`: `47.47 / 54.11 / 62.16`, `+rotate+RS-DINO`: `48.72 / 54.70 / 62.56`, `+rotate+RS-DINO+RCLIP`: `48.76 / 54.94 / 63.11`). The main conclusions regarding the effectiveness of RS-DINO remain unchanged.

We sincerely apologize for any confusion caused by these earlier discrepancies and greatly appreciate the community's careful feedback. Please refer to the latest arXiv revision and this repository for the most accurate details.


> **Note**  
> The author sincerely invites you to contribute to this repository so that we can further improve our open-source work together.  
> If you **encounter any questions or find our any errors**, please feel free to open an issue on GitHub or contact me directly via email at [my email](mailto:libingyu0205@mail.ustc.edu.cn)       (libingyu0205@mail.ustc.edu.cn).


## 🚀 Updates​
- [x] 2025/9/12: init repository.
- [x] 2025/9/18: release the trained weight.
- [x] 2026/6/30: move Pi-Seg to https://github.com/LiBingyu01/Pi-Seg, enjoy.
- [x] 2026/10/22: submit the open-sourced dataset in huggingface. (already in Baidu Netdisk [OVSISBench](https://pan.baidu.com/s/1eXPwAbXRIecuy0-ZR6u0-Q?pwd=USTC) )
- [x] 2026/12/29: updated the arXiv revision & errata notice (parameter count per Issue #24, removal of inconsistent appendix per-class tables, and Table 3 alignment with Table 2).

## 🚩 TO DO​


## Introduction
Open-Vocabulary Remote Sensing Image Segmentation (OVRSIS), an emerging task that adapts Open-Vocabulary Segmentation (OVS) to the remote sensing (RS) domain, remains underexplored due to the absence of a unified evaluation benchmark and the domain gap between natural and RS images.
To bridge these gaps, we first establish a standardized OVRSIS benchmark (**OVRSISBench**) based on widely-used RS segmentation datasets, enabling consistent evaluation across methods. Using this benchmark, we comprehensively evaluate several representative OVS/OVRSIS models and reveal their limitations when directly applied to remote sensing scenarios.
Building on these insights, we propose **RSKT-Seg**, a novel open-vocabulary segmentation framework tailored for remote sensing. RSKT-Seg integrates three key components: (1) a Multi-Directional Cost Map Aggregation (RS-CMA) module that captures rotation-invariant visual cues by computing vision-language cosine similarities across multiple directions; (2) an Efficient Cost Map Fusion (RS-Fusion) transformer, which jointly models spatial and semantic dependencies with a lightweight dimensionality reduction strategy; and (3) a Remote Sensing Knowledge Transfer (RS-Transfer) module that injects pre-trained knowledge and facilitates domain adaptation via enhanced upsampling.
Extensive experiments on the benchmark show that RSKT-Seg consistently outperforms strong OVS baselines by +3.8 mIoU and +5.9 mACC, while achieving 2× faster inference through efficient aggregation. Our anonymous code is in the appendix. 

### 🌟 New Task: Open-Vocabulary Remote Sensing Semantic Segmantation (OVRSIS)
![](assets/fig_01.png)
- OVRSIS aims at segmenting ```arbitrary``` semantic class in remote sensing domain. 
- OVRSIS methods need ```no finetuning``` adapting to ```new classes```.

### 🌟 New Approach: RSKT-Seg (Remote Sensing Image Segmentation with Domain Adaptation)
![](assets/fig_method.png)
- We propose RSKT-seg, a novel framework for open-vocabulary segmentation in remote sensing with Domain Adaptation.
- A multi-direction remote sensing cost map aggregation (RS-CMA) framework is designed, which is capable of accurately capturing rotation-invariant features in remote sensing images.
- An efficient cost map aggregation method (RS-Fusion) is presented which enables faster training and inference speeds without sacrificing accuracy.
- Remote Sensing Knowledge Transfer (RS-Transfer) module is introduced to enable effective model transfer to the remote sensing domain.

### 🌟 Great Performance: More Accurate and Faster Inference Speed with fewer trainable parameters
![](assets/fig_speed_miou.png)

| Method | train time(ms/iteration) | total param.(M) | trainable param(M) |
| ---- | ---- | ---- | ---- |
| SED | 8.60 | 180.76 | 89.59 |
| Cat-Seg | 9.60 | **154.29** | 127.55 |
| OVRS | 18.53 | 154.32 | 127.57 |
| RSKT-Seg | **7.96** | 334.62 | **59.89** | 

## Prepare *open-sourced* datasets
We have expanded the existing dataset from before to form a more comprehensive dataset evaluation.
![](assets/fig_dataset.png)

### Download Datasets: 
Download DLRSD, iSAID, Potsdam, Vaihingen, LoveDA, UAVid, UDD5, VDD from [OVSISBench](https://pan.baidu.com/s/1eXPwAbXRIecuy0-ZR6u0-Q?pwd=USTC) with password: **USTC**

- Download *open-sourced* Datasets.
- Put it into ```./datasets```

## Installation
An example of installation is shown below:
```
conda create -n RSKT-Seg python=3.8
conda activate RSKT-Seg
conda install pytorch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 pytorch-cuda=11.8 -c pytorch -c nvidia
pip install -r requirements.txt
```
- Linux with Python ≥ 3.8 required
- Ensure that the versions of PyTorch, TorchVision, and Detectron2 are compatible. For more information, refer to [pytorch.org](https://pytorch.org) and the  [Detectron2 install guide](https://detectron2.readthedocs.io/tutorials/install.html).


## Prepare *open-sourced* pretrained .pth file
### Prepare CLIP ViT encoder pretrained file
- Download *open-sourced* [ViT-B/32](https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt) for remoteclip initialization. 
- Download *open-sourced* [ViT-B/16](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt) for CLIP encoder base.
- Download *open-sourced* [ViT-L/14@336px](https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt) for CLIP encoder large.

And you can put it in the ```./pretrain``` and modify the ```RSKT_Seg\third_party\clip.py```.

    pretrained = {
    "ViT-B/32": "./pretrained/ViT-B-32.pt",
    "ViT-B/16": "./pretrained/ViT-B-16.pt",
    "ViT-L/14@336px": "./pretrained/ViT-L-14-336px.pt",
    }

to the path to the pretrain.

### Prepare DINO ViT encoder pretrained file
- Download *open-sourced* [DINO](https://drive.google.com/file/d/1kH0wDM_Hl4sEQJG8JjILCo0RTx65X7zV/view)
- Put it into the ```./pretrain```, and change the ```DINO_WEIGHTS``` in ```./configs```.

### Prepare RemoteCLIP ViT encoder pretrained file
- Download *open-sourced* [RemoteCLIP-ViT-B-32.pt](https://huggingface.co/chendelong/RemoteCLIP/tree/main)

- Put it into the ```./pretrain```, and change the ```CLIP_PRETRAINED_WEIGHTS_REMOTE``` in ```./configs```.

### Prepare RSKT-Seg pretrained file

Download the pre-trained weights of our [RSKT-Seg](https://pan.baidu.com/s/1xX6TBLAn3Xypsq-IZI3azw?pwd=USTC). The weights for DLRSD+ViT-L were lost, so we re-trained a new set of weights, which have better open-vocabulary performance than the previous ones.
| Method | Backbone | Type   | DLRSD          | iSAID          | LoveDA         | Potsdam        | UAVid          | UDD5           | Vaihingen      | VDD            | Mean of All Datasets |
|--------|----------|--------|----------------|----------------|----------------|----------------|----------------|----------------|----------------|----------------|-----------------------|
| RSKT   | ViT-L    | OVRSIS | 91.58 / 95.41  | 56.88 / 74.48  | 31.43 / 55.23  | 37.14 / 53.75  | 23.88 / 38.75  | 45.73 / 59.40  | 42.29 / 63.03  | 40.55 / 58.75  | 46.18 / 62.35        |

## Training and Evaluation
After you prepare all the datasets and pretrained files:

- Using the ```KEY_run.sh``` for Training and Evaluation
- Using the ```KEY_reproduce.sh``` to reproduce our results
  
## Visualization
- Using the ```KEY_vis.sh``` for Visualization

- For the Cost Map Visualization please use ```RSKT_Seg\visualize_corr.py```.


## 📖 Citation

If you find **OVRSISBench** or **RSKT-Seg** useful in your research, please consider citing our **AAAI 2026 (Oral)** paper and our **AAAI 2027** follow-up work (**Pi-Seg / OVRSISBench V2**):

```bibtex
@inproceedings{li2026exploring,
  title={Exploring efficient open-vocabulary segmentation in the remote sensing},
  author={Li, Bingyu and Dong, Haocheng and Zhang, Da and Zhao, Zhiyuan and Sun, Hao and Gao, Junyu},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={40},
  number={8},
  pages={5982--5991},
  year={2026}
}

@misc{li2026perturbation,
  title={Perturbation-Regularized Open-Vocabulary Remote Sensing Segmentation with Unified Multi-Domain Evaluation},
  author={Bingyu Li and Tao Huo and Haocheng Dong and Da Zhang and Zhiyuan Zhao and Junyu Gao and Xuelong Li},
  year={2026},
  eprint={2604.15652},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2604.15652}
}
```


## Acknowledgement
We sincerely appreciate the invaluable contributions of numerous open-source projects and datasets that have supported our work, including but not limited to [DETECTRON2](https://github.com/facebookresearch/detectron2), [CAT-SEG](https://github.com/cvlab-kaist/CAT-Seg), [SAMRS](https://github.com/ViTAE-Transformer/SAMRS), [GSNET](https://github.com/yecy749/GSNet), [LoveDA](https://github.com/Junjue-Wang/LoveDA](https://github.com/yecy749/GSNet?tab=readme-ov-file)), [OVRS](https://github.com/caoql98/OVRS))

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=LiBingyu01/RSKT-Seg&type=Date)](https://www.star-history.com/#LiBingyu01/RSKT-Seg&Date)
