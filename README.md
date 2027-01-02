
<h2 align="center">Multimodal Chain-of-Thought Reasoning: A Comprehensive Survey</h2>
<!-- <h1 align="center">Awesome-MCoT</h1> -->
<div align="center">

[![arXiv](https://img.shields.io/badge/arXiv-2503.12605-b31b1b?style=plastic&logo=arxiv)](https://arxiv.org/abs/2503.12605)
[![Maintenance](https://img.shields.io/badge/Maintenance-FF9800?style=plastic&logo=maintenance&logoColor=white)](https://github.com/yaotingwangofficial/Awesome-MCoT/issues/1)
[![Discussion](https://img.shields.io/badge/Discussion-Open-brightgreen?style=plastic&logo=discussion&logoColor=white)](https://github.com/yaotingwangofficial/Awesome-MCoT/discussions)
[![WeChat](https://img.shields.io/badge/WeChat-007ACC?style=plastic&logo=wechat&logoColor=white)](https://github.com/yaotingwangofficial/Awesome-MCoT/issues/4)
[![Slack](https://img.shields.io/badge/Slack-Join%20Us-brightgreen?style=plastic&logo=slack)](https://join.slack.com/t/mcot/shared_invite/zt-329e3dpuf-Fr~umfXWlhxONrdgERKSaQ)


</div>


> 💡 *You're very welcome to join our discussion (on WeChat or Slack) on the topic of multimodal reasoning.*  
> 📌 *Please feel free to ping us for any possibly missed related work — see [CONTRIBUTING.md](CONTRIBUTING.md) for how to suggest a paper.*


<p align="center">
  <img src="assets/cover-teasure-map.png" width="85%" alt="MCoT cover figure">
</p>



# 🎇 Introduction

Multimodal chain-of-thought (MCoT) reasoning has garnered attention for its ability to enhance ***step-by-step*** reasoning in multimodal contexts, particularly within multimodal large language models (MLLMs). Current MCoT research explores various methodologies to address the challenges posed by images, videos, speech, audio, 3D data, and structured data, achieving success in fields such as robotics, healthcare, and autonomous driving. However, despite these advancements, the field lacks a comprehensive review that addresses the numerous remaining challenges.

To fill this gap, we present [**_the first systematic survey of MCoT reasoning_**](https://arxiv.org/abs/2503.12605), elucidating the foundational concepts and definitions pertinent to this area. Our work includes a detailed taxonomy and an analysis of existing methodologies across different applications, as well as insights into current challenges and future research directions aimed at fostering the development of multimodal reasoning.

<p align="center">
  <img src="assets/mcot_timeline-1.png" width="90%" alt="MCoT research timeline">
</p>


---



### Updates
> 2025-05-20: We upload the Chinese language version, enjoy! <br>
> 2025-04-25: We gain 500 stars! Thank you all! <br>
> 2025-03-18: We release the Awesome-MCoT repo and survey. 

---
# 📕 Table of Contents

- [🎖 MCoT Datasets and Benchmarks](#-mcot-datasets-and-benchmarks)
  - [Training with rationale](#tab-1-datasets-for-mcot-training-with-rationale)
  - [Evaluation without rationale](#tab-2-benchmarks-for-mcot-evaluation-without-rationale)
  - [Evaluation with rationale](#tab-3-benchmarks-for-mcot-evaluation-with-rationale)
- [🎊 Multimodal Reasoning via RL](#-multimodal-reasoning-via-rl)
- [✨ MCoT Over Various Modalities](#-mcot-over-various-modalities)
  - [MCoT Reasoning Over Image](#mcot-reasoning-over-image)
  - [MCoT Reasoning Over Video](#mcot-reasoning-over-video) 
  - [MCoT Reasoning Over 3D](#mcot-reasoning-over-3d) 
  - [MCoT Reasoning Over Audio and Speech](#mcot-reasoning-over-audio-and-speech) 
  - [MCoT Reasoning Over Table and Chart](#mcot-reasoning-over-table-and-chart) 
  - [Cross-modal CoT Reasoning](#cross-modal-cot-reasoning) 
- [🔥 MCoT Methodologies](#-mcot-methodologies)
  - [Rationale Construction](#rationale-construction)
  - [Structural Reasoning](#structural-reasoning)
  - [Information Enhancing](#information-enhancing)
  - [Objective Granularity](#objective-granularity)
  - [Multimodal Rationale](#multimodal-rationale)
  - [Test-Time Scaling](#test-time-scaling)
- [🎨 Applications with MCoT Reasoning](#-applications-with-mcot-reasoning)
  - [Embodied AI](#embodied-ai)
  - [Agentic System](#agentic-system)
  - [Autonomous Driving](#autonomous-driving)
  - [Medical and Healthcare](#medical-and-healthcare)
  - [Social and Human](#social-and-human)
  - [Multimodal Generation](#multimodal-generation)
- [🚀 Useful Links](#-useful-links)
- [❤️ Citation](#%EF%B8%8F-citation)
- [⭐️ Star History](#%EF%B8%8F-star-history)

---

# 🎖 MCoT Datasets and Benchmarks
* "MC" and "Open" refer to multiple-choice and open-ended answer formats.
* "T", "I", "V", and "A" represent Text, Image, Video, and Audio, respectively.

### Tab-1: Datasets for MCoT _Training_ _with_ Rationale. 
| Datasets                  | Year | Task              | Domain               | Modality | Format         | Samples   |
|:---------------------------:|:------:|:-------------------:|:----------------------:|:----------:|:----------------:|:-----------:|
| [ScienceQA](https://scienceqa.github.io/)                 | 2022 | VQA               | Science              | T, I     | MC             | 21K       |
| [A-OKVQA](https://github.com/allenai/aokvqa)                   | 2022 | VQA               | Common               | T, I     | MC             | 25K       |
| [EgoCoT](https://github.com/EmbodiedGPT/EgoCOT_Dataset)                    | 2023 | VideoQA           | Common               | T, V     | Open           | 200M      |
| [VideoCoT](https://arxiv.org/pdf/2407.05355)                  | 2024 | VideoQA           | Human Action         | T, V     | Open           | 22K       |
| [VideoEspresso](https://github.com/hshjerry/VideoEspresso)             | 2024 | VideoQA           | Common               | T, V     | Open           | 202,164   |
| [EMMA-X](https://github.com/declare-lab/Emma-X)                    | 2024 | Robot Manipulation| Indoor               | T, V     | Robot Actions  | 60K       |
| [M3CoT](https://github.com/LightChen233/M3CoT)                     | 2024 | VQA               | Science, Math, Common| T, I     | MC             | 11.4K     |
| [MAVIS](https://github.com/ZrrSkywalker/MAVIS)                     | 2024 | ScienceQA         | Math                 | T, I     | MC and Open    | 834K      |
| [LLaVA-CoT-100k](https://github.com/PKU-YuanGroup/LLaVA-CoT)            | 2024 | VQA               | Common, Science      | T, I     | MC and Open    | 834K      |
| [MAmmoTH-VL](https://mammoth-vl.github.io/)                | 2024 | Diverse           | Diverse              | T, I     | MC and Open    | 12M       |
| [Mulberry-260k](https://github.com/HJYao00/Mulberry)             | 2024 | Diverse           | Diverse              | T, I     | MC and Open    | 260K      |
| [MM-Verify](https://github.com/Aurora-slz/MM-Verify)                 | 2025 | MathQA            | Math                 | T, I     | MC and Open    | 59,772    |
| [VisualPRM400K](https://internvl.github.io/blog/2025-03-13-VisualPRM/)             | 2025 | ScienceQA         | Math, Science        | T, I     | MC and Open    | 400K      |
| [R1-OneVision](https://github.com/Fancy-MLLM/R1-Onevision)              | 2025 | Diverse           | Diverse              | T, I     | MC and Open    | 155K      |
| [CogEmo-40K](https://github.com/MSA-LMC/CogEmo) | 2027 | Emotion Reasoning | Affective Computing | T, V, A | MC and Open | 38,532 |



### Tab-2: Benchmarks for MCoT _Evaluation_ _without_ Rationale.
| Datasets                  | Year | Task              | Domain               | Modality | Format         | Samples   |
|:---------------------------:|:------:|:-------------------:|:----------------------:|:----------:|:----------------:|:-----------:|
| [MMMU](https://mmmu-benchmark.github.io/)                      | 2023 | VQA               | Arts, Science        | T, I     | MC and Open    | 11.5K     |
| [SEED](https://github.com/ailab-cvc/seed-bench)                      | 2023 | VQA               | Common               | T, I     | MC             | 19K       |
| [MathVista](https://mathvista.github.io/)                 | 2023 | ScienceQA         | Math                 | T, I     | MC and Open    | 6,141     |
| [MathVerse](https://mathverse-cuhk.github.io/)                 | 2024 | ScienceQA         | Math                 | T, I     | MC and Open    | 15K       |
| [Math-Vision](https://github.com/mathllm/MATH-V)               | 2024 | ScienceQA         | Math                 | T, I     | MC and Open    | 3040      |
| [MeViS](https://henghuiding.github.io/MeViS/)                     | 2023 | Referring VOS     | Common               | T, V     | Dense Mask     | 2K        |
| [VSIBench](https://github.com/vision-x-nyu/thinking-in-space)                  | 2024 | VideoQA           | Indoor               | T, V     | MC and Open    | 5K        |
| [HallusionBench](https://github.com/tianyi-lab/HallusionBench)            | 2024 | VQA               | Common               | T, I     | Yes-No         | 1,129     |
| [AV-Odyssey](https://av-odyssey.github.io/)                | 2024 | AVQA              | Common               | T, V, A  | MC             | 4,555     |
| [AVHBench](https://github.com/kaist-ami/AVHBench)                  | 2024 | AVQA              | Common               | T, V, A  | Open           | 5,816     |
| [RefAVS-Bench](https://github.com/GeWu-Lab/Sounding-Object-Segmentation-Preference)              | 2024 | Referring AVS     | Common               | T, V, A  | Dense Mask     | 4,770     |
| [MMAU](https://mmaubench.github.io/)                      | 2024 | AQA               | Common               | T, A     | MC             | 10K       |
| [AVTrustBench](https://arxiv.org/pdf/2501.02135)              | 2025 | AVQA              | Common               | T, V, A  | MC and Open    | 600K      |
| [MIG-Bench](https://github.com/thunlp/Migician)                 | 2025 | Multi-image Grounding | Common          | T, I     | BBox           | 5.89K     |
| [MedAgentsBench](https://github.com/gersteinlab/medagents-benchmark)            | 2025 | MedicalQA         | Medical              | T, I     | MC and Open    | 862       |
| [OSWorld](https://github.com/xlang-ai/OSWorld)            | 2024 | Agent         | Real Comp. Env.              | T, I     | Agent Action    |  369       |
| [AgentClinic](https://github.com/SamuelSchmidgall/AgentClinic)            | 2024 | MedicalQA         | Medical              | T, I     | Open    |  335    |





### Tab-3: Benchmarks for MCoT _Evaluation_ _with_ Rationale.
| Datasets                  | Year | Task              | Domain               | Modality | Format         | Samples   |
|:---------------------------:|:------:|:-------------------:|:----------------------:|:----------:|:----------------:|:-----------:|
| [CoMT](https://github.com/czhhzc/CoMT)                      | 2024 | VQA               | Common               | T, I     | MC             | 3,853     |
| [OmniBench](https://m-a-p.ai/OmniBench/)                 | 2024 | VideoQA           | Common               | T, I, A  | MC             | 1,142     |
| [WorldQA](https://zhangyuanhan-ai.github.io/WorldQA/)                   | 2024 | VideoQA           | Common               | T, V, A  | Open           | 1,007     |
| [MiCEval](https://github.com/alenai97/miceval)                   | 2024 | VQA               | Common               | T, I     | Open           | 643       |
| [OlympiadBench](https://github.com/OpenBMB/OlympiadBench)             | 2024 | ScienceQA         | Maths, Physics       | T, I     | Open           | 8,476     |
| [MME-CoT](https://mmecot.github.io/)                  | 2025 | VQA               | Science, Math, Common| T, I     | MC and Open    | 1,130     |
| [EMMA](https://github.com/hychaochao/EMMA)                      | 2025 | VQA               | Science              | T, I     | MC and Open    | 2,788     |
| [VisualProcessBench](https://huggingface.co/datasets/OpenGVLab/VisualProcessBench)        | 2025 | ScienceQA         | Math, Science        | T, I     | MC and Open    | 2,866     |
| [CogEmo-Bench](https://github.com/MSA-LMC/CogEmo) | 2027 | Emotion Reasoning | Affective Computing | T, V, A | MC and Open | 1,008 |



---



# 🎊 Multimodal Reasoning via RL
* The following table concludes the techniques used by MLLMs with RL for better long-MCoT reasoning, where "T", "I", "V", and "A" represent Text, Image, Video, and Audio, respectively.
* In summary, RL unlocks complex reasoning and `aha-moment` without SFT, demonstrating its potential to enhance model capabilities through iterative self-improvement and rule-based approaches, ultimately paving the way for more advanced and autonomous multimodal reasoning systems.

| Model                  | Foundational LLMs | Modality              | Learning               | Cold Start | Algorithm         | Aha-moment   |
|:---------------------------:|:------:|:-------------------:|:----------------------:|:----------:|:----------------:|:-----------:|
| [Deepseek-R1-Zero](https://github.com/deepseek-ai/DeepSeek-R1)                      | Deepseek-V3 | T               | RL               | ❌   | GRPO             | ✅    |
| [Deepseek-R1](https://github.com/deepseek-ai/DeepSeek-R1)                     | Deepseek-V3 | T               | SFT+RL               | ✅    | GRPO             | -   |
| [LLaVA-Reasoner](https://github.com/RifleZhang/LLaVA-Reasoner-DPO)                        | LLaMA3-LLaVA-NEXT-8B | T,I               | SFT+RL               | ✅    | DPO             | -   |
| [Insight-V](https://github.com/dongyh20/Insight-V)                      | Deepseek-V3 | T,I                | SFT+RL               | ✅    | DPO             | -   |
| [Multimodal-Open-R1](https://github.com/EvolvingLMMs-Lab/open-r1-multimodal)                       | Qwen2-VL-7B-Instruct | T,I                | RL               | ❌   | GRPO             | ❌   |
| [R1-OneVision](https://github.com/Fancy-MLLM/R1-Onevision)                      | Qwen2.5-VL-7B-Instruct | T,I                | SFT               | -   | -             | -   |
| [R1-V](https://github.com/Deep-Agent/R1-V)                       | Qwen2.5-VL | T,I                | RL               | ❌   | GRPO             | ❌   |
| [VLM-R1](https://github.com/om-ai-lab/VLM-R1)                      | Qwen2.5-VL | T,I                | RL               | ❌   | GRPO             | ❌   |
| [LMM-R1](https://github.com/TideDra/lmm-r1)                     | Qwen2.5-VL-Instruct-3B | T,I                | RL               | ❌   | PPO             | ❌   |
| [Curr-ReFT](https://github.com/ding523/Curr_REFT)                      | Qwen2.5-VL-3B | T,I                | RL+SFT               | ❌   | GRPO             | -   |
| [Seg-Zero](https://github.com/dvlab-research/Seg-Zero)                      | Qwen2.5-VL-3B + SAM2 | T,I                | RL               | ❌   | GRPO             | ❌   |
| [MM-Eureka](https://github.com/ModalMinds/MM-EUREKA)                    | InternVL2.5-Instruct-8B | T,I                | SFT+RL               | ✅  | RLOO             | -   |
| [MM-Eureka-Zero](https://github.com/ModalMinds/MM-EUREKA)                      | InternVL2.5-Pretrained-38B | T,I                | RL               | ❌   | GRPO             | ✅    |
| [VisualThinker-R1-Zero](https://github.com/turningpoint-ai/VisualThinker-R1-Zero)                       | Qwen2-VL-2B | T,I                | RL               | ❌   | GRPO             | ✅    |
| [Easy-R1](https://github.com/hiyouga/EasyR1)                        | Qwen2.5-VL | T,I                | RL               | ❌   | GRPO             | -   |
|  [Open-R1-Video](https://github.com/Wang-Xiaodong1899/Open-R1-Video)                       | Qwen2-VL-7B | T,I,V             | RL               | ❌   | GRPO             | ❌   |
| [R1-Omni](https://github.com/HumanMLLM/R1-Omni)                      | HumanOmni-0.5B  | T,I,V,A             | SFT+RL               | ✅  | GRPO             | -  |
| [VisRL](https://github.com/zhangquanchen/VisRL)                      | Qwen2.5-VL-7B  | T,I            | SFT+RL               | ✅  | DPO             | -  |
| [R1-VL](https://arxiv.org/abs/2503.12937)                      | Qwen2-VL-7B  | T,I            | RL               | ❌  | StepGRPO             | -  |
| [OpenVLThinker](https://github.com/yihedeng9/OpenVLThinker) | Qwen2.5-VL-7B-Instruct | T,I | SFT+RL | ✅ | GRPO | - |
| [EchoInk-R1](https://arxiv.org/abs/2505.04623) | Qwen2.5-Omni-7B | T, I, A | RL | ❌ | GRPO | ✅ |
| [Web-CogReasoner](https://arxiv.org/abs/2508.01858) | Qwen2.5-VL-7B | T, I | SFT | - | - | -
| [ViRA](https://github.com/huawei-lin/ViRA) | Qwen (9B/27B) | T,I | RL | ❌ | CrossRPO | - |
| [GTR](https://arxiv.org/abs/2503.08525) | LLaVA-7B | T, I | RL | ❌ | PPO + Guided Thought | - |
| [GTR-Turbo](https://arxiv.org/abs/2512.13043) | Qwen2.5-VL | T, I | RL + Self-Distillation | ❌ | Multi-turn RL | - |
---
<!-- CVPR-8A2BE2 -->
<!-- WACV-6a5acd -->
<!-- NIPS-CD5C5C -->
<!-- ICML-FF7F50 -->
<!-- ICCV-00CED1 -->
<!-- ECCV-1e90ff -->
<!-- TPAMI-BC8F8F -->
<!-- IJCAI-228b22 -->
<!-- AAAI-c71585 -->
<!-- arXiv-b22222 -->
<!-- ACL-191970 -->
<!-- EMNLP-191970 -->
<!-- TPAMI-ffa07a -->


# ✨ MCoT Over Various Modalities
### MCoT Reasoning Over Image


<details open>
<summary><b>2026</b> &nbsp;·&nbsp; 16 papers</summary>

- [**ViRA: Toward Ultra-High-Resolution Visual Agents via Cross-Input Relative Policy Optimization**](https://arxiv.org/abs/2611.21605) [![Paper](https://img.shields.io/badge/Arxiv-2611.21605-b31b1b.svg?logo=arXiv)](https://arxiv.org/abs/2611.21605) [![GitHub](https://img.shields.io/badge/Code-GitHub-181717.svg?logo=github)](https://github.com/huawei-lin/ViRA) [![Hugging Face](https://img.shields.io/badge/Model%20%26%20Bench-HuggingFace-yellow)](https://huggingface.co/collections/huaweilin/vira)
- [**ImgCoT: Compressing Long Chain of Thought into Compact Visual Tokens for Efficient Multimodal Reasoning**](https://arxiv.org/abs/2601.22730) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2601.22730) <!-- 01-26 -->
- [**Do MLLMs Really See It: Reinforcing Visual Attention in Multimodal LLMs**](https://arxiv.org/abs/2602.08241) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2602.08241) <!-- 02-26 -->
- [**MIRROR: Multimodal Iterative Reasoning via Reflection on Visual Regions**](https://arxiv.org/abs/2602.18746) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2602.18746) <!-- 02-26 -->
- [**Annotation-Free Visual Reasoning for High-Resolution Large Multimodal Models via Reinforcement Learning**](https://arxiv.org/abs/2602.23615) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2602.23615) <!-- 02-26 -->
- [**Thinking with Images as Continuous Actions: Numerical Visual Chain-of-Thought**](https://arxiv.org/abs/2602.23959) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2602.23959) <!-- 02-26 -->
- [**PaLMR: Towards Faithful Visual Reasoning via Multimodal Process Alignment**](https://arxiv.org/abs/2603.06652) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2603.06652) <!-- 03-26 -->
- [**VaLR: Vision-aligned Latent Reasoning for Multi-modal Large Language Model**](https://arxiv.org/abs/2602.04476) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2602.04476) <!-- 02-26 -->
- [**CrystaL: Spontaneous Emergence of Visual Latents in MLLMs**](https://arxiv.org/abs/2602.20980) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2602.20980) <!-- 02-26 -->
- **Imagination Helps Visual Reasoning, But Not Yet in Latent Space** <!-- TODO: add arXiv URL --> <!-- 26 -->
- [**LanteRn: Latent Visual Structured Reasoning**](https://arxiv.org/abs/2603.25629) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2603.25629) <!-- 03-26 -->
- [**Decompose, Look, and Reason: Reinforced Latent Reasoning for VLMs**](https://arxiv.org/abs/2604.07518) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2604.07518) <!-- 04-26 -->
- [**Visual Latents Know More Than They Say: Unsilencing Latent Reasoning in MLLMs**](https://arxiv.org/abs/2605.02735) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2605.02735) <!-- 05-26 -->
- [**Retrieve, Integrate, and Synthesize: Spatial-Semantic Grounded Latent Visual Reasoning**](https://arxiv.org/abs/2605.07106) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2605.07106) <!-- 05-26 -->
- [**What is Holding Back Latent Visual Reasoning?**](https://arxiv.org/abs/2605.18445) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2605.18445) <!-- 05-26 -->
- [**Reinforced Attention Learning**](https://arxiv.org/abs/2602.04884) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2602.04884) <!-- 02-26 -->
- [**Reasoning with Image Generation**](https://arxiv.org/abs/2609.16409) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2609.16409) [![Project](https://img.shields.io/badge/Project-Page-blue)](https://hector.gr/reimagin/) <!-- 09-26 -->

</details>
<details>
<summary><b>2025</b> &nbsp;·&nbsp; 25 papers</summary>

- [**Imagine while Reasoning in Space: Multimodal Visualization-of-Thought**](https://arxiv.org/abs/2501.07542) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2501.07542) <!-- 01-25 -->

- [**Visual Thoughts: A Unified Perspective of Understanding Multimodal Chain-of-Thought**](https://arxiv.org/abs/2505.15510) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2505.15510) <!-- 05-25 -->

- [**Multimodal Chain of Continuous Thought for Latent-Space Reasoning in Vision-Language Models**](https://arxiv.org/abs/2508.12587) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2508.12587) <!-- 08-25 -->

- [**MM-Verify: Enhancing Multimodal Reasoning with Chain-of-Thought Verification**](https://arxiv.org/abs/2502.13383) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2502.13383) <!-- 02-25 -->

- [**Openvlthinker: An early exploration to complex vision-language reasoning via iterative self-improvement**](https://arxiv.org/abs/2503.17352) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2503.17352) <!-- 03-25 -->

- [**LaV-CoT: Language-Aware Visual CoT with Multi-Aspect Reward Optimization for Real-World Multilingual VQA**](https://arxiv.org/abs/2509.10026) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2509.10026) <!-- 09-25 -->

- [**Embodied-Reasoner: Synergizing Visual Search, Reasoning, and Action for Embodied Interactive Tasks**](https://arxiv.org/abs/2503.21696) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2503.21696) [![Star](https://img.shields.io/github/stars/zwq2018/embodied_reasoner.svg?style=social&label=Star)](https://github.com/zwq2018/embodied_reasoner) [![Star](https://img.shields.io/badge/HuggingFace-FFD700)](https://huggingface.co/datasets/zwq2018/embodied_reasoner)<!-- 03-25 -->

- [**VLM-R1**](https://github.com/om-ai-lab/VLM-R1) [![Star](https://img.shields.io/github/stars/om-ai-lab/VLM-R1.svg?style=social&label=Star)](https://github.com/om-ai-lab/VLM-R1)

- [**MM-Eureka: Exploring Visual Aha Moment with Rule-based Large-scale Reinforcement Learning**](https://github.com/ModalMinds/MM-EUREKA) [![Star](https://img.shields.io/github/stars/ModalMinds/MM-EUREKA.svg?style=social&label=Star)](https://github.com/ModalMinds/MM-EUREKA) <!-- 03-25 -->

- [**Vision-R1: Incentivizing Reasoning Capability in Multimodal Large Language Models**](https://arxiv.org/abs/2503.06749) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2503.06749)  [![Star](https://img.shields.io/github/stars/Osilly/Vision-R1.svg?style=social&label=Star)](https://github.com/Osilly/Vision-R1)

- [**VisRL: Intention-Driven Visual Perception via Reinforced Reasoning**](https://arxiv.org/abs/2503.07523) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2503.07523) [![Star](https://img.shields.io/github/stars/zhangquanchen/VisRL.svg?style=social&label=Star)](https://github.com/zhangquanchen/VisRL)

- [**VR1-VL: Learning to Reason with Multimodal Large Language Models via Step-wise Group Relative Policy Optimization**](https://arxiv.org/abs/2503.12937) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2503.12937) [![Star](https://img.shields.io/github/stars/jingyi0000/R1-VL.svg?style=social&label=Star)](https://github.com/jingyi0000/R1-VL)

- [**R1-Onevision: Advancing Generalized Multimodal Reasoning through Cross-Modal Formalization**](https://arxiv.org/abs/2503.10615) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2503.10615)  [![Star](https://img.shields.io/github/stars/Fancy-MLLM/R1-onevision.svg?style=social&label=Star)](https://github.com/Fancy-MLLM/R1-onevision)

- [**LMM-R1: Empowering 3B LMMs with Strong Reasoning Abilities Through Two-Stage Rule-Based RL**](https://arxiv.org/abs/2503.07536) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2503.07536)  [![Star](https://img.shields.io/github/stars/TideDra/lmm-r1.svg?style=social&label=Star)](https://github.com/TideDra/lmm-r1)  <!-- 03-25 -->

- [**LVisual-RFT: Visual Reinforcement Fine-Tuning**](https://arxiv.org/abs/2503.01785) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2503.01785)  [![Star](https://img.shields.io/github/stars/Liuziyu77/Visual-RFT.svg?style=social&label=Star)](https://github.com/Liuziyu77/Visual-RFT)  <!-- 03-25 -->

- [**Boosting the Generalization and Reasoning of Vision Language Models with Curriculum Reinforcement Learning**](https://arxiv.org/abs/2503.07065) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2503.07065)  <!-- 03-25 -->

- [**R1-Zero's "Aha Moment" in Visual Reasoning on a 2B Non-SFT Model**](https://arxiv.org/abs/2503.05132) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2503.05132)  [![Star](https://img.shields.io/github/stars/turningpoint-ai/VisualThinker-R1-Zero.svg?style=social&label=Star)](https://github.com/turningpoint-ai/VisualThinker-R1-Zero)  <!-- 03-25 -->

- [**CreatiLayout: Siamese Multimodal Diffusion Transformer for Creative Layout-to-Image Generation**](https://arxiv.org/abs/2412.03859) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2412.03859)  [![Star](https://img.shields.io/github/stars/HuiZhang0812/CreatiLayout.svg?style=social&label=Star)](https://github.com/HuiZhang0812/CreatiLayout) <!-- 03-25 -->

- [**Seg-Zero: Reasoning-Chain Guided Segmentation via Cognitive Reinforcement**](https://arxiv.org/abs/2503.06520) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2503.06520)  [![Star](https://img.shields.io/github/stars/dvlab-research/Seg-Zero.svg?style=social&label=Star)](https://github.com/dvlab-research/Seg-Zero) <!-- 03-25 -->

- [**Sketch-of-Thought: Efficient LLM Reasoning with Adaptive Cognitive-Inspired Sketching**](https://arxiv.org/abs/2503.05179) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2503.05179) [![Star](https://img.shields.io/github/stars/SimonAytes/SoT.svg?style=social&label=Star)](https://github.com/SimonAytes/SoT)  

- [**Boosting Multimodal Reasoning with MCTS-Automated Structured Thinking**](https://arxiv.org/abs/2502.02339) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2502.02339)  <!-- 02-25 -->

- [**Virgo: A Preliminary Exploration on Reproducing o1-like MLLM**](https://arxiv.org/abs/2501.01904) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2501.01904)  [![Star](https://img.shields.io/github/stars/RUCAIBox/Virgo.svg?style=social&label=Star)](https://github.com/RUCAIBox/Virgo) <!-- 02-25 -->

- [**LLaVA-CoT: Let Vision Language Models Reason Step-by-Step**](https://arxiv.org/abs/2411.10440) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2411.10440)  [![Star](https://img.shields.io/github/stars/PKU-YuanGroup/LLaVA-CoT.svg?style=social&label=Star)](https://github.com/PKU-YuanGroup/LLaVA-CoT) <!-- 02-25 -->

- [**Multimodal Open R1**](https://github.com/EvolvingLMMs-Lab/open-r1-multimodal) [![Star](https://img.shields.io/github/stars/EvolvingLMMs-Lab/open-r1-multimodal.svg?style=social&label=Star)](https://github.com/EvolvingLMMs-Lab/open-r1-multimodal) <!-- 01-25 -->

- [**Easy-R1**](https://github.com/hiyouga/EasyR1) [![Star](https://img.shields.io/github/stars/hiyouga/EasyR1.svg?style=social&label=Star)](https://github.com/hiyouga/EasyR1)

- [**R1V**](https://github.com/Deep-Agent/R1-V) [![Star](https://img.shields.io/github/stars/Deep-Agent/R1-V.svg?style=social&label=Star)](https://github.com/Deep-Agent/R1-V)

- [**RedStar: Does Scaling Long-CoT Data Unlock Better Slow-Reasoning Systems?**](https://arxiv.org/abs/2501.11284) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2501.11284)  [![Star](https://img.shields.io/badge/HuggingFace-FFD700)](https://huggingface.co/RedStar-Reasoning) <!-- 01-25 -->

- [**LlamaV-o1: Rethinking Step-by-step Visual Reasoning in LLMs**](https://arxiv.org/abs/2501.06186) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2501.06186)  [![Star](https://img.shields.io/github/stars/mbzuai-oryx/LlamaV-o1.svg?style=social&label=Star)](https://github.com/mbzuai-oryx/LlamaV-o1) <!-- 01-25 -->

- [**RelationLMM: Large Multimodal Model as Open and Versatile Visual Relationship Generalist**](https://ieeexplore.ieee.org/document/10845195) ![Paper](https://img.shields.io/badge/TPAMI-FFA07A) <!-- 01-25 -->

- [**Imagine while Reasoning in Space: Multimodal Visualization-of-Thought**](https://arxiv.org/abs/2501.07542) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2501.07542) <!-- 01-25 -->

- [**Can We Generate Images with CoT? Let's Verify and Reinforce Image Generation Step by Step**](https://arxiv.org/abs/2501.13926) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2501.13926)  [![Star](https://img.shields.io/github/stars/ZiyuGuo99/Image-Generation-CoT.svg?style=social&label=Star)](https://github.com/ZiyuGuo99/Image-Generation-CoT) <!-- 01-25 -->

</details>

<details>
<summary><b>2024</b> &nbsp;·&nbsp; 30 papers</summary>

- [**Mind's Eye of LLMs: Visualization-of-Thought Elicits Spatial Reasoning in Large Language Models**](https://arxiv.org/abs/2404.03622) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2404.03622) <!-- 04-24 -->

- [**Mulberry: Empowering MLLM with o1-like Reasoning and Reflection via Collective Monte Carlo Tree Search**](https://arxiv.org/abs/2412.18319) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2412.18319)  [![Star](https://img.shields.io/github/stars/HJYao00/Mulberry.svg?style=social&label=Star)](https://github.com/HJYao00/Mulberry) <!-- 12-24 -->

- [**AR-MCTS: Progressive Multimodal Reasoning via Active Retrieval**](https://arxiv.org/abs/2412.14835) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2412.14835) <!-- 12-24 -->  

- [**Perception Tokens Enhance Visual Reasoning in Multimodal Language Models**](https://arxiv.org/abs/2412.03548v2) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2412.03548v2) [![Star](https://img.shields.io/github/stars/mahtabbigverdi/Aurora.svg?style=social&label=Star)](https://github.com/mahtabbigverdi/Aurora/tree/main) <!-- 12-24 -->

- [**PKRD-CoT: A Unified Chain-of-thought Prompting for Multi-Modal Large Language Models in Autonomous Driving**](https://arxiv.org/abs/2412.02025) ![Paper](https://img.shields.io/badge/ICONIP-2F4F4F) <!-- 12-24 -->

- [**MAmmoTH-VL: Eliciting Multimodal Reasoning with Instruction Tuning at Scale**](https://arxiv.org/abs/2412.05237) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2412.05237)  [![Star](https://img.shields.io/github/stars/MAmmoTH-VL/MAmmoTH-VL.svg?style=social&label=Star)](https://github.com/MAmmoTH-VL/MAmmoTH-VL) <!-- 12-24 -->

- [**Insight-V: Exploring Long-Chain Visual Reasoning with Multimodal Large Language Models**](https://arxiv.org/abs/2411.14432) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2411.14432)  [![Star](https://img.shields.io/github/stars/dongyh20/Insight-V.svg?style=social&label=Star)](https://github.com/dongyh20/Insight-V) <!-- 11-24 -->

- [**Visual Sketchpad: Sketching as a Visual Chain of Thought for Multimodal Language Models**](https://arxiv.org/abs/2406.09403) ![Paper](https://img.shields.io/badge/NIPS-CD5C5C)  [![Star](https://img.shields.io/github/stars/Yushi-Hu/VisualSketchpad.svg?style=social&label=Star)](https://github.com/Yushi-Hu/VisualSketchpad)  <!-- 11-24 -->

- [**Visual CoT: Advancing MLLMs with a Comprehensive Dataset and Benchmark for Chain-of-Thought Reasoning**](https://arxiv.org/abs/2403.16999) ![Paper](https://img.shields.io/badge/NIPS-CD5C5C) [![Star](https://img.shields.io/github/stars/deepcs233/Visual-CoT.svg?style=social&label=Star)](https://github.com/deepcs233/Visual-CoT)  <!-- 11-24 -->

- [**Enhancing Large Vision Language Models with Self-Training on Image Comprehension**](https://arxiv.org/abs/2405.19716) ![Paper](https://img.shields.io/badge/NIPS-CD5C5C) [![Star](https://img.shields.io/github/stars/yihedeng9/STIC.svg?style=social&label=Star)](https://github.com/yihedeng9/STIC) <!-- 11-24 -->

- [**PS-CoT-Adapter: adapting plan-and-solve chain-of-thought for ScienceQA**](https://link.springer.com/article/10.1007/s11432-024-4211-9) ![Paper](https://img.shields.io/badge/SCIC-2F4F4F) [![Star](https://img.shields.io/github/stars/Sunhxxin/PS-CoT-Adapter.svg?style=social&label=Star)](https://github.com/Sunhxxin/PS-CoT-Adapter)  <!-- 11-24 -->

- [**Improve Vision Language Model Chain-of-thought Reasoning**](https://arxiv.org/abs/2410.16198) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2410.16198)  [![Star](https://img.shields.io/github/stars/RifleZhang/LLaVA-Reasoner-DPO.svg?style=social&label=Star)](https://github.com/RifleZhang/LLaVA-Reasoner-DPO) <!-- 10-24 -->

- [**Mind's Eye of LLMs: Visualization-of-Thought Elicits Spatial Reasoning in Large Language Models**](https://arxiv.org/abs/2404.03622) ![Paper](https://img.shields.io/badge/NIPS-CD5C5C)  [![Star](https://img.shields.io/github/stars/sitloboi2012/Visualization-of-Thought.svg?style=social&label=Star)](https://github.com/sitloboi2012/Visualization-of-Thought) <!-- 10-24 -->

- [**R-CoT: Reverse Chain-of-Thought Problem Generation for Geometric Reasoning in Large Multimodal Models**](https://arxiv.org/abs/2410.17885) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2410.17885) [![Star](https://img.shields.io/github/stars/dle666/r-cot.svg?style=social&label=Star)](https://github.com/dle666/r-cot) <!-- 10-24 -->

- [**DCoT: Dual Chain-of-Thought Prompting for Large Multimodal Models**](https://openreview.net/forum?id=0saecDOdh2) ![Paper](https://img.shields.io/badge/ACML-808080) <!-- 10-24 -->

- [**Visual-O1: Understanding Ambiguous Instructions via Multi-modal Multi-turn Chain-of-thoughts Reasoning**](https://arxiv.org/abs/2410.03321) ![Paper](https://img.shields.io/badge/ICLR-32CD32)  [![Star](https://img.shields.io/github/stars/kodenii/Visual-O1.svg?style=social&label=Star)](https://github.com/kodenii/Visual-O1) <!-- 10-24 -->

- [**Chain-of-Exemplar: Enhancing Distractor Generation for Multimodal Educational Question Generation**](https://aclanthology.org/2024.acl-long.432/) ![Paper](https://img.shields.io/badge/ACL-191970) [![Star](https://img.shields.io/github/stars/Luohh5/Chain-of-Exemplar.svg?style=social&label=Star)](https://github.com/Luohh5/Chain-of-Exemplar)  <!-- 08-24 -->

- [**A Picture Is Worth a Graph: A Blueprint Debate Paradigm for Multimodal Reasoning**](https://arxiv.org/abs/2403.14972) ![Paper](https://img.shields.io/badge/ACMMM-FFFF00) [![Star](https://img.shields.io/github/stars/thecharm/BDoG.svg?style=social&label=Star)](https://github.com/thecharm/BDoG) <!-- 08-24 -->
 
- [**DetToolChain: A New Prompting Paradigm to Unleash Detection Ability of MLLM**](https://arxiv.org/abs/2403.12488) ![Paper](https://img.shields.io/badge/ECCV-1e90ff)  [![Star](https://img.shields.io/github/stars/yixuan730/DetToolChain.svg?style=social&label=Star)](https://github.com/yixuan730/DetToolChain) <!-- 07-24 -->

- [**RAGAR, Your Falsehood Radar: RAG-Augmented Reasoning for Political Fact-Checking using Multimodal Large Language Models**](https://arxiv.org/abs/2404.12065) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2404.12065) <!-- 07-24 -->

- [**PromptCoT: Align Prompt Distribution via Adapted Chain-of-Thought**](https://ieeexplore.ieee.org/iel8/10654794/10654797/10656469.pdf) ![Paper](https://img.shields.io/badge/CVPR-8A2BE2)  <!-- 06-24 -->

- [**MC-CoT: A Modular Collaborative CoT Framework for Zero-shot Medical-VQA with LLM and MLLM Integration**](https://arxiv.org/abs/2410.04521) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2410.04521) [![Star](https://img.shields.io/github/stars/thomaswei-cn/MC-CoT.svg?style=social&label=Star)](https://github.com/thomaswei-cn/MC-CoT)

- [**Enhancing Semantics in Multimodal Chain of Thought via Soft Negative Sampling**](https://aclanthology.org/2024.lrec-main.537/) ![Paper](https://img.shields.io/badge/COLING-191970)  <!-- 05-24 -->

- [**Multimodal Chain-of-Thought Reasoning in Language Models**](https://arxiv.org/abs/2302.00923) ![Paper](https://img.shields.io/badge/TMLR-FFA07A) [![Star](https://img.shields.io/github/stars/amazon-science/mm-cot.svg?style=social&label=Star)](https://github.com/amazon-science/mm-cot) 


- [**Cantor: Inspiring Multimodal Chain-of-Thought of MLLM**](https://arxiv.org/abs/2404.16033) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2404.16033) [![Star](https://img.shields.io/github/stars/ggg0919/cantor.svg?style=social&label=Star)](https://github.com/ggg0919/cantor) <!-- 04-24 -->

- [**TextCoT: Zoom In for Enhanced Multimodal Text-Rich Image Understanding**](https://arxiv.org/abs/2404.09797) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2404.09797) [![Star](https://img.shields.io/github/stars/bzluan/TextCoT.svg?style=social&label=Star)](https://github.com/bzluan/TextCoT) <!-- 04-24 -->

- [**Beyond Chain-of-Thought, Effective Graph-of-Thought Reasoning in Language Models**](https://arxiv.org/abs/2305.16582) ![Paper](https://img.shields.io/badge/ACL-191970) [![Star](https://img.shields.io/github/stars/Zoeyyao27/Graph-of-Thought.svg?style=social&label=Star)](https://github.com/Zoeyyao27/Graph-of-Thought) <!-- 03-24 -->

- [**Chain-of-Spot: Interactive Reasoning Improves Large Vision-Language Models**](https://arxiv.org/abs/2403.12966) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2403.12966) [![Star](https://img.shields.io/github/stars/dongyh20/Chain-of-Spot.svg?style=social&label=Star)](https://github.com/dongyh20/Chain-of-Spot)  <!-- 03-24 -->

- [**Compositional Chain-of-Thought Prompting for Large Multimodal Models**](https://arxiv.org/abs/2311.17076) ![Paper](https://img.shields.io/badge/CVPR-8A2BE2) [![Star](https://img.shields.io/github/stars/chancharikmitra/CCoT.svg?style=social&label=Star)](https://github.com/chancharikmitra/CCoT)

- [**KAM-CoT: Knowledge Augmented Multimodal Chain-of-Thoughts Reasoning**](https://arxiv.org/abs/2401.12863) ![Paper](https://img.shields.io/badge/AAAI-c71585) <!-- 01-24 -->

- [**CoCoT: Contrastive Chain-of-Thought Prompting for Large Multimodal Models with Multiple Image Inputs**](https://arxiv.org/abs/2401.02582) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2401.02582) <!-- 01-24 -->

</details>

<details>
<summary><b>2023</b> &nbsp;·&nbsp; 10 papers</summary>

- [**CoTDet: Affordance Knowledge Prompting for Task Driven Object Detection**](https://openaccess.thecvf.com/content/ICCV2023/papers/Tang_CoTDet_Affordance_Knowledge_Prompting_for_Task_Driven_Object_Detection_ICCV_2023_paper.pdf) ![Paper](https://img.shields.io/badge/ICCV-00CED1)  [![Star](https://img.shields.io/github/stars/toneyaya/cotdet.svg?style=social&label=Star)](https://toneyaya.github.io/cotdet)

- [**Dolphins: Multimodal Language Model for Driving**](https://arxiv.org/abs/2312.00438) ![Paper](https://img.shields.io/badge/ECCV-1e90ff) [![Star](https://img.shields.io/github/stars/vlm-driver/Dolphins.svg?style=social&label=Star)](https://github.com/vlm-driver/Dolphins)  <!-- 12-23 -->

- [**Multi-modal Latent Space Learning for Chain-of-Thought Reasoning in Language Models**](https://ojs.aaai.org/index.php/AAAI/article/view/29776/31338) ![Paper](https://img.shields.io/badge/AAAI-c71585) [![Star](https://img.shields.io/github/stars/shimurenhlq/DPMM-COT.svg?style=social&label=Star)](https://github.com/shimurenhlq/DPMM-COT) <!-- 11-23 -->

- [**The Art of SOCRATIC QUESTIONING: Recursive Thinking with Large Language Models**](https://arxiv.org/abs/2305.14999) ![Paper](https://img.shields.io/badge/ACL-191970) [![Star](https://img.shields.io/github/stars/VT-NLP/SOCRATIC-QUESTIONING.svg?style=social&label=Star)](https://github.com/VT-NLP/SOCRATIC-QUESTIONING) <!-- 11-23 -->

- [**Chain of Images for Intuitively Reasoning**](https://arxiv.org/abs/2311.09241) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2311.09241)  [![Star](https://img.shields.io/github/stars/GraphPKU/CoI.svg?style=social&label=Star)](https://github.com/GraphPKU/CoI) <!-- 11-23 -->

- [**CPSeg: Finer-grained Image Semantic Segmentation via Chain-of-Thought Language Prompting**](https://arxiv.org/abs/2310.16069) ![Paper](https://img.shields.io/badge/WACV-6a5acd)   <!-- 10-23 -->

- [**DDCoT: Duty-Distinct Chain-of-Thought Prompting for Multimodal Reasoning in Language Models**](https://arxiv.org/abs/2310.16436) ![Paper](https://img.shields.io/badge/NIPS-CD5C5C) [![Star](https://img.shields.io/github/stars/SooLab/DDCOT.svg?style=social&label=Star)](https://github.com/SooLab/DDCOT)  <!-- 10-23 -->

- [**Thinking Like an Expert:Multimodal Hypergraph-of-Thought (HoT) Reasoning to boost Foundation Modals**](https://arxiv.org/abs/2308.06207) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2308.06207)  <!-- 08-23 -->

- [**LayoutLLM-T2I: Eliciting Layout Guidance from LLM for Text-to-Image Generation**](https://arxiv.org/abs/2308.05095) ![Paper](https://img.shields.io/badge/ACMMM-yellow)  [![Star](https://img.shields.io/github/stars/LayoutLLM-T2I/LayoutLLM-T2I.svg?style=social&label=Star)](https://github.com/LayoutLLM-T2I/LayoutLLM-T2I)  <!-- 08-23 -->

- [**See, Think, Confirm: Interactive Prompting Between Vision and Language Models for Knowledge-based Visual Reasoning**](https://arxiv.org/abs/2301.05226) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2301.05226)  <!-- 01-23 -->



-----

</details>

### MCoT Reasoning Over Video


<details open>
<summary><b>2026</b> &nbsp;·&nbsp; 4 papers</summary>

- [**Video-o3: Native Interleaved Clue Seeking for Long Video Multi-Hop Reasoning**](https://arxiv.org/abs/2601.23224) [![Paper](https://img.shields.io/badge/ICML-FF7F50)](https://arxiv.org/abs/2601.23224) [![Star](https://img.shields.io/github/stars/MCG-NJU/Video-o3.svg?style=social&label=Star)](https://github.com/MCG-NJU/Video-o3) <!-- 01-26 -->

- [**Spatial-Interactor: Learning Spatial Reasoning through Interaction with the Observable Physical World**](https://arxiv.org/abs/2609.23038) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2609.23038) [![Star](https://img.shields.io/github/stars/ZJU-OmniAI/Spatial-Interactor.svg?style=social&label=Star)](https://github.com/ZJU-OmniAI/Spatial-Interactor) <!-- 09-26 -->

- [**Think-as-You-See: Streaming Chain-of-Thought Reasoning for Large Vision-Language Models**](https://arxiv.org/abs/2603.02872) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2603.02872) <!-- 03-26 -->
- [**Reinforcing Video Reasoning with Focused Thinking**](https://arxiv.org/abs/2505.24718) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2505.24718) <!-- 01-26 -->

</details>
<details>
<summary><b>2025</b> &nbsp;·&nbsp; 4 papers</summary>


- [**CoS: Chain-of-Shot Prompting for Long Video Understanding**](https://arxiv.org/abs/2502.06428) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2502.06428) <!-- 02-25 -->

- [**Videochat-r1: Enhancing spatio-temporal perception via reinforcement fine-tuning**](https://arxiv.org/abs/2504.06958) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2504.06958) <!-- 04-25 -->

- [**FrameMind: Frame-Interleaved Video Reasoning via Reinforcement Learning**](https://arxiv.org/abs/2509.24008) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2509.24008) <!-- 09-25 -->

- [**Video-R1: Towards Super Reasoning Ability in Video Understanding**](https://github.com/tulerfeng/Video-R1) [![Star](https://img.shields.io/github/stars/tulerfeng/Video-R1.svg?style=social&label=Star)](https://github.com/tulerfeng/Video-R1)

- [**CoS: Chain-of-Shot Prompting for Long Video Understanding**](https://arxiv.org/abs/2502.06428) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2502.06428) [![Star](https://img.shields.io/github/stars/lwpyh/CoS_codes.svg?style=social&label=Star)](https://github.com/lwpyh/CoS_codes)   <!-- 02-25 -->

- [**video-SALMONN-o1: Reasoning-enhanced Audio-visual Large Language Model**](https://arxiv.org/abs/2502.06428) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2502.06428) [![Star](https://img.shields.io/github/stars/BriansIDP/video-SALMONN-o1.svg?style=social&label=Star)](https://github.com/BriansIDP/video-SALMONN-o1)   <!-- 02-25 -->
  
- [**Following Clues, Approaching the Truth: Explainable Micro-Video Rumor Detection via Chain-of-Thought Reasoning**](https://openreview.net/pdf/6c509d93a31887cb5e3feaae2a453c392028dfdb.pdf) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://openreview.net/pdf/6c509d93a31887cb5e3feaae2a453c392028dfdb.pdf)    <!-- 01-25 -->

</details>

<details>
<summary><b>2024</b> &nbsp;·&nbsp; 9 papers</summary>


- [**Videocot: A video chain-of-thought dataset with active annotation tool**](https://arxiv.org/abs/2407.05355) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2407.05355) <!-- 07-24 -->

- [**VideoEspresso: A Large-Scale Chain-of-Thought Dataset for Fine-Grained Video Reasoning via Core Frame Selection**](https://arxiv.org/abs/2411.14794) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2411.14794) <!-- 11-24 -->

- [**Analyzing Key Factors Influencing Emotion Prediction Performance of VLLMs in Conversational Contexts**](https://aclanthology.org/2024.emnlp-main.331.pdf) ![Paper](https://img.shields.io/badge/EMNLP-191970)    <!-- 11-24 -->

- [**Interpretable Video based Stress Detection with Self-Refine Chain-of-thought Reasoning**](https://arxiv.org/abs/2410.09449) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2410.09449)   <!-- 11-24 -->

- [**TI-PREGO: Chain of Thought and In-Context Learning for Online Mistake Detection in PRocedural EGOcentric Videos**](https://arxiv.org/abs/2411.02570) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2411.02570)  <!-- 11-24 -->

- [**CaRDiff: Video Salient Object Ranking Chain of Thought Reasoning for Saliency Prediction with Diffusion**](https://arxiv.org/abs/2408.12009) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2408.12009)  <!-- 08-24 -->

- [**DreamFactory: Pioneering Multi-Scene Long Video Generation with a Multi-Agent Framework**](https://arxiv.org/abs/2408.11788) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2408.11788)   <!-- 08-24 -->

- [**Large Vision-Language Models as Emotion Recognizers in Context Awareness**](https://arxiv.org/abs/2407.11300) ![Paper](https://img.shields.io/badge/ACML-808080) [![Star](https://img.shields.io/github/stars/ydk122024/CAER.svg?style=social&label=Star)](https://github.com/ydk122024/CAER)    <!-- 07-24 -->

- [**Hallucination Mitigation Prompts Long-term Video Understanding**](https://arxiv.org/abs/2406.11333) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2406.11333) [![Star](https://img.shields.io/github/stars/lntzm/CVPR24Track-LongVideo.svg?style=social&label=Star)](https://github.com/lntzm/CVPR24Track-LongVideo)  <!-- 06-24 -->

- [**Video-of-Thought: Step-by-Step Video Reasoning from Perception to Cognition**](https://arxiv.org/abs/2501.03230) ![Paper](https://img.shields.io/badge/ICML-FF7F50) [![Star](https://img.shields.io/github/stars/scofield7419/Video-of-Thought.svg?style=social&label=Star)](https://github.com/scofield7419/Video-of-Thought)  <!-- 05-24 -->

- [**AntGPT: Can Large Language Models Help Long-term Action Anticipation from Videos?**](https://arxiv.org/abs/2307.16368) ![Paper](https://img.shields.io/badge/ICLR-8A2BE2) [![Star](https://img.shields.io/github/stars/brown-palm/AntGPT.svg?style=social&label=Star)](https://github.com/brown-palm/AntGPT)  <!-- 04-24 -->

</details>

<details>
<summary><b>2023</b> &nbsp;·&nbsp; 2 papers</summary>


- [**Let's Think Frame by Frame with VIP: A Video Infilling and Prediction Dataset for Evaluating Video Chain-of-Thought**](https://arxiv.org/abs/2305.13903) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2305.13903) <!-- 05-23 -->

- [**Let's Think Frame by Frame with VIP: A Video Infilling and Prediction Dataset for Evaluating Video Chain-of-Thought**](https://arxiv.org/abs/2305.13903) ![Paper](https://img.shields.io/badge/EMNLP-191970) [![Star](https://img.shields.io/github/stars/vaishnaviHimakunthala/VIP.svg?style=social&label=Star)](https://github.com/vaishnaviHimakunthala/VIP)  <!-- 11-23 -->

- [**IntentQA: Context-aware Video Intent Reasoning**](https://openaccess.thecvf.com/content/ICCV2023/papers/Li_IntentQA_Context-aware_Video_Intent_Reasoning_ICCV_2023_paper.pdf) ![Paper](https://img.shields.io/badge/ICCV-00CED1) [![Star](https://img.shields.io/github/stars/JoseponLee/IntentQA.svg?style=social&label=Star)](https://github.com/JoseponLee/IntentQA)  <!-- 01-23 -->

----------

</details>

### MCoT Reasoning Over 3D
<details open>
<summary><b>2026</b> &nbsp;·&nbsp; 1 paper</summary>

- [**Spatial Harness: Grounding Spatial Reasoning in Executable World States with Physics Engines**](https://arxiv.org/abs/2611.11344) [![Paper](https://img.shields.io/badge/NeurIPS_2026-8A2BE2)](https://arxiv.org/abs/2611.11344) [![Star](https://img.shields.io/github/stars/tmlr-group/Spatial-Harness.svg?style=social&label=Star)](https://github.com/tmlr-group/Spatial-Harness) <!-- 11-08 -->

</details>

<details open>
<summary><b>2025</b> &nbsp;·&nbsp; 3 papers</summary>

- [**3D-R1: Enhancing Reasoning in 3D VLMs for Unified Scene Understanding**](https://arxiv.org/abs/2507.23478) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2507.23478) <!-- 07-25 -->

- [**SceneCOT: Eliciting Grounded Chain-of-Thought Reasoning in 3D Scenes**](https://www.arxiv.org/abs/2510.16714) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://www.arxiv.org/abs/2510.16714)[![Star](https://img.shields.io/github/stars/SceneCOT.svg?style=social&label=Star)](https://github.com/SceneCOT/scenecot)     <!-- 10-19 --> 
- [**Integrating Chain-of-Thought for Multimodal Alignment: A Study on 3D Vision-Language Learning**](https://arxiv.org/as/2503.06232) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/as/2503.06232)    <!-- 03-25 --> 

</details>

<details>
<summary><b>2024</b> &nbsp;·&nbsp; 3 papers</summary>

- [**CoT3DRef: Chain-of-Thoughts Data-Efficient 3D Visual Grounding**](https://arxiv.org/abs/2310.06214) ![Paper](https://img.shields.io/badge/ICLR-8A2BE2) [![Star](https://img.shields.io/github/stars/eslambakr/CoT3D_VG.svg?style=social&label=Star)](https://github.com/eslambakr/CoT3D_VG)     <!-- 10-24 --> 

- [**L3GO: Language Agents with Chain-of-3D-Thoughts for Generating Unconventional Objects**](https://arxiv.org/abs/2402.09052) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2402.09052)    <!-- 02-24 --> 

- [**3D-PreMise: Can Large Language Models Generate 3D Shapes with Sharp Features and Parametric Control?**](https://arxiv.org/abs/2401.06437) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2401.06437)    <!-- 01-24 -->

</details>

<details>
<summary><b>2023</b> &nbsp;·&nbsp; 1 papers</summary>


- [**Gen2Sim: Scaling up Robot Learning in Simulation with Generative Models**](https://arxiv.org/abs/2310.18308) ![Paper](https://img.shields.io/badge/ICRA-000080) [![Star](https://img.shields.io/github/stars/pushkalkatara/Gen2Sim.svg?style=social&label=Star)](https://github.com/pushkalkatara/Gen2Sim)  

 



</details>

### MCoT Reasoning Over Audio and Speech
<details open>
<summary><b>2025</b> &nbsp;·&nbsp; 6 papers</summary>


- **ThinkSound: Chain-of-Thought Reasoning in Multimodal Large Language Models for Audio Generation and Editing** <!-- TODO: add arXiv URL --> <!-- 01-25 -->

- **Audio-Thinker: Guiding Audio Language Model When and How to Think via Reinforcement Learning** <!-- TODO: add arXiv URL --> <!-- 05-25 -->

- [**EchoInk-R1**](https://arxiv.org/abs/2505.04623) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2505.04623) [![Star](https://img.shields.io/github/stars/HarryHsing/EchoInk.svg?style=social&label=Star)](https://github.com/HarryHsing/EchoInk) <!-- 03-25 -->  

- [**R1-AQA: Reinforcement Learning Outperforms Supervised Fine-Tuning: A Case Study on Audio Question Answering**](https://arxiv.org/abs/2503.11197v1)[![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2503.11197v1) [![Star](https://img.shields.io/github/stars/xiaomi-research/r1-aqa.svg?style=social&label=Star)](https://github.com/xiaomi-research/r1-aqa) <!-- 03-25 -->  

- [**Audio-Reasoner: Improving Reasoning Capability in Large Audio Language Models**](https://arxiv.org/abs/2503.02318) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2503.02318)  <!-- 03-25 -->  

- [**Audio-CoT: Exploring Chain-of-Thought Reasoning in Large Audio Language Model**](https://arxiv.org/abs/2501.07246) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2501.07246) <!-- 01-25 -->  

- [**Both Ears Wide Open: Towards Language-Driven Spatial Audio Generation**](https://arxiv.org/abs/2410.10676) ![Paper](https://img.shields.io/badge/ICLR-8A2BE2) [![Star](https://img.shields.io/github/stars/PeiwenSun2000/Both-Ears-Wide-Open.svg?style=social&label=Star)](https://github.com/PeiwenSun2000/Both-Ears-Wide-Open) <!-- 02-25 -->

- [**Leveraging Chain of Thought towards Empathetic Spoken Dialogue without Corresponding Question-Answering Data**](https://arxiv.org/abs/2501.10937) ![Paper](https://img.shields.io/badge/ICASSP-FFC0CB) <!-- 01-25 -->  

- [**Thinking with Sound: Audio Chain-of-Thought Enables Multimodal Reasoning in Large Audio-Language Models**](https://arxiv.org/abs/2509.21749) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2509.21749) <!-- 09-25 -->

</details>

<details>
<summary><b>2024</b> &nbsp;·&nbsp; 2 papers</summary>

- [**CoT-ST: Enhancing LLM-based Speech Translation with Multimodal Chain-of-Thought**](https://arxiv.org/abs/2409.19510) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2409.19510) [![Star](https://img.shields.io/github/stars/X-LANCE/SLAM-LLM.svg?style=social&label=Star)](https://github.com/X-LANCE/SLAM-LLM/tree/main/examples/st_covost2) <!-- 09-24 -->

- [**SpeechGPT-Gen: Scaling Chain-of-Information Speech Generation**](https://arxiv.org/abs/2401.13527) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2401.13527) [![Star](https://img.shields.io/github/stars/0nutation/SpeechGPT.svg?style=social&label=Star)](https://github.com/0nutation/SpeechGPT)  <!-- 01-24 -->




</details>

<details>
<summary><b>2023</b> &nbsp;·&nbsp; 2 papers</summary>

- [**Speechgpt: Empowering large language models with intrinsic cross-modal conversational abilities**](https://arxiv.org/abs/2305.11000) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2305.11000) <!-- 05-23 -->

- [**Audiopalm: A large language model that can speak and listen**](https://arxiv.org/abs/2306.12925) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2306.12925) <!-- 06-23 -->

</details>

### MCoT Reasoning Over Table and Chart
<details open>
<summary><b>2025</b> &nbsp;·&nbsp; 2 papers</summary>

- [**Multimodal Graph Constrastive Learning and Prompt for ChartQA**](https://arxiv.org/abs/2501.04303) [![arXiv](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2501.04303) <!-- 01-25 -->

- [**ReFocus: Visual Editing as a Chain of Thought for Structured Image Understanding**](https://arxiv.org/abs/2501.05452) [![arXiv](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2501.05452)  [![Star](https://img.shields.io/github/stars/zeyofu/ReFocus_Code.svg?style=social&label=Star)](https://github.com/zeyofu/ReFocus_Code) <!-- 01-25 -->

</details>

<details>
<summary><b>2024</b> &nbsp;·&nbsp; 2 papers</summary>

- [**LayoutLLM: Layout Instruction Tuning with Large Language Models for Document Understanding**](https://arxiv.org/pdf/2404.05225) ![Paper](https://img.shields.io/badge/CVPR-8A2BE2)  <!-- 04-24 -->

- [**Chain-of-Table: Evolving Tables in the Reasoning Chain for Table Understanding**](https://arxiv.org/abs/2401.04398) ![ICLR](https://img.shields.io/badge/ICLR-1a1a1a)  [![Star](https://img.shields.io/github/stars/google-research/chain-of-table.svg?style=social&label=Star)](https://github.com/google-research/chain-of-table)  <!-- 01-24 -->

</details>

<details>
<summary><b>2023</b> &nbsp;·&nbsp; 1 papers</summary>

- [**TableGPT: Towards Unifying Tables, Nature Language and Commands into One GPT**](https://arxiv.org/abs/2307.08674) ![ACL](https://img.shields.io/badge/ACL-191970)  [![Star](https://img.shields.io/github/stars/microsoft/Table-GPT.svg?style=social&label=Star)](https://github.com/microsoft/Table-GPT)   <!-- 08-23 -->




</details>

### Cross-modal CoT Reasoning

<details open>
<summary><b>2027</b> &nbsp;·&nbsp; 1 paper</summary>

- [**From Surface to Depth: Towards Cognitive Appraisal Reasoning in Multimodal Emotion Understanding**](https://arxiv.org/abs/2610.11918) [![Paper](https://img.shields.io/badge/ICLR-355C7D)](https://arxiv.org/abs/2610.11918) [![Star](https://img.shields.io/github/stars/MSA-LMC/CogEmo.svg?style=social&label=Star)](https://github.com/MSA-LMC/CogEmo) <!-- 04-27 -->

</details>

<details open>
<summary><b>2026</b> &nbsp;·&nbsp; 1 papers</summary>

- [**UniVLR: Unifying Text and Vision in Visual Latent Reasoning for Multimodal LLMs**](https://arxiv.org/abs/2605.11856) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2605.11856) <!-- 05-26 -->

</details>
<details>
<summary><b>2025</b> &nbsp;·&nbsp; 1 papers</summary>

- [**R1-Omni: Explainable Omni-Multimodal Emotion Recognition with Reinforcement Learning**](https://arxiv.org/abs/2503.05379) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2503.05379) [![Star](https://img.shields.io/github/stars/HumanMLLM/R1-Omni.svg?style=social&label=Star)](https://github.com/HumanMLLM/R1-Omni)   <!-- 03-25 -->

</details>

<details>
<summary><b>2024</b> &nbsp;·&nbsp; 4 papers</summary>

- [**Chain of Empathy: Enhancing Empathetic Response of Large Language Models Based on Psychotherapy Models**](https://arxiv.org/abs/2311.04915) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2311.04915)    <!-- 09-24 -->

- [**Multimodal PEAR Chain-of-Thought Reasoning for Multimodal Sentiment Analysis**](https://dl.acm.org/doi/10.1145/3672398) ![Paper](https://img.shields.io/badge/ACMMM-FFD700)    <!-- 09-24 -->

- [**Can Textual Semantics Mitigate Sounding Object Segmentation Preference?**](https://arxiv.org/abs/2407.10947) ![Paper](https://img.shields.io/badge/ECCV-1e90ff) [![Star](https://img.shields.io/github/stars/GeWu-Lab/Sounding-Object-Segmentation-Preference.svg?style=social&label=Star)](https://github.com/GeWu-Lab/Sounding-Object-Segmentation-Preference) <!-- 07-24 -->

- [**AVQA-CoT: When CoT Meets Question Answering in Audio-Visual Scenarios**](https://sightsound.org/papers/2024/Li_AVQA-CoT_When_CoT_Meets_Question_Answering_in_Audio-Visual_Scenarios.pdf) ![Paper](https://img.shields.io/badge/Workshop-228b22)  





</details>

# 🔥 MCoT Methodologies

## Rationale Construction

MCoT reasoning methodologies primarily concern the construction of rationales and can be categorized into three distinct types: prompt-based, plan-based, and learning-based methods:
<p align="center">
  <img src="assets/mcot_method_relationale_construction.png" width="100%">
</p>

1) Prompt-based MCoT reasoning employs carefully designed prompts, including instructions or in-context demonstrations, to guide models in generating rationales during inference, typically in zero-shot or few-shot settings. 

- [**Leveraging Chain of Thought towards Empathetic Spoken Dialogue without Corresponding Question-Answering Data**](https://arxiv.org/abs/2501.10937) ![Paper](https://img.shields.io/badge/ICASSP-FFC0CB) <!-- 01-25 -->  

- [**Let's Think Frame by Frame with VIP: A Video Infilling and Prediction Dataset for Evaluating Video Chain-of-Thought**](https://arxiv.org/abs/2305.13903) ![Paper](https://img.shields.io/badge/EMNLP-191970) [![Star](https://img.shields.io/github/stars/vaishnaviHimakunthala/VIP.svg?style=social&label=Star)](https://github.com/vaishnaviHimakunthala/VIP)  <!-- 11-23 -->


2) Plan-based MCoT reasoning enables models to dynamically explore and refine thoughts during the reasoning process. 

- [**A Picture Is Worth a Graph: A Blueprint Debate Paradigm for Multimodal Reasoning**](https://arxiv.org/abs/2403.14972) ![Paper](https://img.shields.io/badge/ACMMM-FFFF00) [![Star](https://img.shields.io/github/stars/thecharm/BDoG.svg?style=social&label=Star)](https://github.com/thecharm/BDoG) <!-- 08-24 -->

- [**Soft-Prompting with Graph-of-Thought for Multi-modal Representation Learning**](https://aclanthology.org/2024.lrec-main.1306/) ![Paper](https://img.shields.io/badge/COLING-191970)  <!-- 05-24 -->

- [**MultiModal Tree of Thoughts**](https://github.com/kyegomez/MultiModal-ToT)  <!-- 05-23 -->

3) Learning-based MCoT reasoning embeds rationale construction within the training or fine-tuning process, requiring models to explicitly learn reasoning skills alongside multimodal inputs. 

- [**Let's Think Outside the Box: Exploring Leap-of-Thought in Large Language Models with Creative Humor Generation**](https://arxiv.org/abs/2312.02439) ![Paper](https://img.shields.io/badge/CVPR-8A2BE2) [![Star](https://img.shields.io/github/stars/sail-sg/CLoT.svg?style=social&label=Star)](https://github.com/sail-sg/CLoT) 


- [**Multimodal Chain-of-Thought Reasoning in Language Models**](https://arxiv.org/abs/2302.00923) ![Paper](https://img.shields.io/badge/TMLR-FFA07A) [![Star](https://img.shields.io/github/stars/amazon-science/mm-cot.svg?style=social&label=Star)](https://github.com/amazon-science/mm-cot) 





## Structural Reasoning
The proposed structural reasoning framework aims to enhance the controllability and interpretability of the rationale generation process. The structured formats can be categorized into three types: asynchronous modality modeling, defined procedure staging, and autonomous procedure staging
<p align="center">
  <img src="assets/mcot_method_Structural_Reasoning.png" width="100%">
</p>

- [**Emma-X: An Embodied Multimodal Action Model with Grounded Chain of Thought and Look-ahead Spatial Reasoning**](https://arxiv.org/abs/2412.11974) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2412.11974) [![Star](https://img.shields.io/github/stars/declare-lab/Emma-X.svg?style=social&label=Star)](https://github.com/declare-lab/Emma-X) <!-- 12-24 -->

- [**Thinking Before Looking: Improving Multimodal LLM Reasoning via Mitigating Visual Hallucination**](https://arxiv.org/abs/2411.12591) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2411.12591) [![Star](https://img.shields.io/github/stars/Terry-Xu-666/visual_inference_chain.svg?style=social&label=Star)](https://github.com/Terry-Xu-666/visual_inference_chain) <!-- 11-24 -->

- [**DetToolChain: A New Prompting Paradigm to Unleash Detection Ability of MLLM**](https://arxiv.org/abs/2403.12488) ![Paper](https://img.shields.io/badge/ECCV-1e90ff)  [![Star](https://img.shields.io/github/stars/yixuan730/DetToolChain.svg?style=social&label=Star)](https://github.com/yixuan730/DetToolChain) <!-- 07-24 -->

- [**Cantor: Inspiring Multimodal Chain-of-Thought of MLLM**](https://arxiv.org/abs/2404.16033) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2404.16033) [![Star](https://img.shields.io/github/stars/ggg0919/cantor.svg?style=social&label=Star)](https://github.com/ggg0919/cantor) <!-- 04-24 -->




## Information Enhancing
Enhancing multimodal inputs facilitates comprehensive reasoning through the integration of expert tools and internal or external knowledge.

<p align="center">
  <img src="assets/mcot_method_Information_Enhancing.png" width="100%">
</p>

- [**Compositional Chain-of-Thought Prompting for Large Multimodal Models**](https://arxiv.org/abs/2311.17076) ![Paper](https://img.shields.io/badge/CVPR-8A2BE2) [![Star](https://img.shields.io/github/stars/chancharikmitra/CCoT.svg?style=social&label=Star)](https://github.com/chancharikmitra/CCoT)

- [**AR-MCTS: Progressive Multimodal Reasoning via Active Retrieval**](https://arxiv.org/abs/2412.14835) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2412.14835) <!-- 12-24 -->  

- [**DetToolChain: A New Prompting Paradigm to Unleash Detection Ability of MLLM**](https://arxiv.org/abs/2403.12488) ![Paper](https://img.shields.io/badge/ECCV-1e90ff)  [![Star](https://img.shields.io/github/stars/yixuan730/DetToolChain.svg?style=social&label=Star)](https://github.com/yixuan730/DetToolChain) <!-- 07-24 -->

- [**Chain of Images for Intuitively Reasoning**](https://arxiv.org/abs/2311.09241) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2311.09241)  [![Star](https://img.shields.io/github/stars/GraphPKU/CoI.svg?style=social&label=Star)](https://github.com/GraphPKU/CoI) <!-- 11-23 -->




## Objective Granularity

<p align="center">
  <img src="assets/mcot_method_Object_Granularity.png" width="100%">
</p>

- [**Grounded Chain-of-Thought for Multimodal Large Language Models**](https://arxiv.org/abs/2503.12799) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2503.12799)  <!-- 03-25 -->

- [**Can Textual Semantics Mitigate Sounding Object Segmentation Preference?**](https://arxiv.org/abs/2407.10947) ![Paper](https://img.shields.io/badge/ECCV-1e90ff) [![Star](https://img.shields.io/github/stars/GeWu-Lab/Sounding-Object-Segmentation-Preference.svg?style=social&label=Star)](https://github.com/GeWu-Lab/Sounding-Object-Segmentation-Preference) <!-- 07-24 -->

- [**Chain-of-Spot: Interactive Reasoning Improves Large Vision-Language Models**](https://arxiv.org/abs/2403.12966) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2403.12966) [![Star](https://img.shields.io/github/stars/dongyh20/Chain-of-Spot.svg?style=social&label=Star)](https://github.com/dongyh20/Chain-of-Spot)  <!-- 03-24 -->


## Multimodal Rationale
The reasoning processes adopt either text-only or multimodal rationales. 
<p align="center">
  <img src="assets/mcot_method_multimodal_rationale.png" width="100%">
</p>

- [**Imagine while Reasoning in Space: Multimodal Visualization-of-Thought**](https://arxiv.org/abs/2501.07542) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2501.07542) <!-- 01-25 -->

- [**Generate Subgoal Images before Act: Unlocking the Chain-of-Thought Reasoning in Diffusion Model for Robot Manipulation with Multimodal Prompts**](https://openaccess.thecvf.com/content/CVPR2024/papers/Ni_Generate_Subgoal_Images_before_Act_Unlocking_the_Chain-of-Thought_Reasoning_in_CVPR_2024_paper.pdf) ![Paper](https://img.shields.io/badge/CVPR-8A2BE2)   <!-- 12-24 -->

- [**T-SciQ: Teaching Multimodal Chain-of-Thought Reasoning via Mixed Large Language Model Signals for Science Question Answering**](https://arxiv.org/abs/2305.03453) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2305.03453) [![Star](https://img.shields.io/github/stars/T-SciQ/T-SciQ.svg?style=social&label=Star)](https://github.com/T-SciQ/T-SciQ)  <!-- 12-23 -->



## Test-time Scaling

<p align="center">
  <img src="assets/mcot_method_Time_Scaling.png" width="100%">
</p>

- [**VisualPRM: An Effective Process Reward Model for Multimodal Reasoning**](https://arxiv.org/abs/2503.10291) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2503.10291)  [![Star](https://img.shields.io/badge/HuggingFace-FFD700)](https://huggingface.co/OpenGVLab/VisualPRM-8B) <!-- 03-25 -->

- [**R1-Zero's "Aha Moment" in Visual Reasoning on a 2B Non-SFT Model**](https://arxiv.org/abs/2503.05132) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2503.05132)  [![Star](https://img.shields.io/github/stars/turningpoint-ai/VisualThinker-R1-Zero.svg?style=social&label=Star)](https://github.com/turningpoint-ai/VisualThinker-R1-Zero)  <!-- 03-25 -->

- [**Boosting Multimodal Reasoning with MCTS-Automated Structured Thinking**](https://arxiv.org/abs/2502.02339) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2502.02339)  <!-- 02-25 -->

- [**QwQ: Reflect Deeply on the Boundaries of the Unknown**](https://qwenlm.github.io/blog/qwq-32b-preview/)  <!-- 01-25 -->

- [**Open R1 Video**](https://github.com/Wang-Xiaodong1899/Open-R1-Video) [![Star](https://img.shields.io/github/stars/Wang-Xiaodong1899/Open-R1-Video.svg?style=social&label=Star)](https://github.com/Wang-Xiaodong1899/Open-R1-Video)   <!-- 01-25 -->

- [**RedStar: Does Scaling Long-CoT Data Unlock Better Slow-Reasoning Systems?**](https://arxiv.org/abs/2501.11284) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2501.11284)  [![Star](https://img.shields.io/badge/HuggingFace-FFD700)](https://huggingface.co/RedStar-Reasoning) <!-- 01-25 -->

- [**Diving into Self-Evolving Training for Multimodal Reasoning**](https://arxiv.org/abs/2412.17451) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2412.17451)  [![Star](https://img.shields.io/github/stars/hkust-nlp/mstar.svg?style=social&label=Star)](https://github.com/hkust-nlp/mstar)  <!-- 12-23 -->

- [**Marco-o1: Towards Open Reasoning Models for Open-Ended Solutions**](https://arxiv.org/abs/2411.14405) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2411.14405) [![Star](https://img.shields.io/github/stars/AIDC-AI/Marco-o1.svg?style=social&label=Star)](https://github.com/AIDC-AI/Marco-o1)  <!-- 12-23 -->

- [**The Synergy Dilemma of Long-CoT SFT and RL: Investigating Post-Training Techniques for Reasoning VLMs**](https://www.arxiv.org/abs/2507.07562) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://www.arxiv.org/abs/2507.07562)  [![Star](https://img.shields.io/github/stars/JierunChen/SFT-RL-SynergyDilemma.svg?style=social&label=Star)](https://github.com/JierunChen/SFT-RL-SynergyDilemma)

---


# 🎨 Applications with MCoT Reasoning 


## Embodied AI

- [**Robotic Control via Embodied Chain-of-Thought Reasoning**](https://arxiv.org/pdf/2407.08693) ![Paper](https://img.shields.io/badge/arxiv-b22222) [![Star](https://img.shields.io/github/stars/MichalZawalski/embodied-CoT.svg?style=social&label=Star)](https://github.com/MichalZawalski/embodied-CoT/) <!-- 03-25 -->

- [**Enhancing Multi-Robot Semantic Navigation Through Multimodal Chain-of-Thought Score Collaboration**](https://arxiv.org/abs/2412.18292) ![Paper](https://img.shields.io/badge/arxiv-b22222) [![Star](https://img.shields.io/github/stars/FrankZxShen/MCoCoNav.svg?style=social&label=Star)](https://github.com/FrankZxShen/MCoCoNav) <!-- 03-25 -->

- [**SpatialCoT: Advancing Spatial Reasoning through Coordinate Alignment and Chain-of-Thought for Embodied Task Planning**](https://arxiv.org/abs/2501.10074) ![Paper](https://img.shields.io/badge/arxiv-b22222) <!-- 01-25 -->

- [**Memory-Driven Multimodal Chain of Thought for Embodied Long-Horizon Task Planning**](https://openreview.net/forum?id=Z1Va3Ue4GF&noteId=Apa0c3T6mm) <!-- 01-24 -->

- [**OOTDiffusion: Outfitting Fusion based Latent Diffusion for Controllable Virtual Try-on**](https://arxiv.org/abs/2403.01779) ![Paper](https://img.shields.io/badge/AAAI-c71585) [![Star](https://img.shields.io/github/stars/levihsu/OOTDiffusion.svg?style=social&label=Star)](https://github.com/levihsu/OOTDiffusion) <!-- 03-24 -->

- [**ManipLLM: Embodied Multimodal Large Language Model for Object-Centric Robotic Manipulation**](https://openaccess.thecvf.com/content/CVPR2024/papers/Li_ManipLLM_Embodied_Multimodal_Large_Language_Model_for_Object-Centric_Robotic_Manipulation_CVPR_2024_paper.pdf) ![Paper](https://img.shields.io/badge/CVPR-8A2BE2) [![Star](https://img.shields.io/github/stars/clorislili/ManipLLM.svg?style=social&label=Star)](https://github.com/clorislili/ManipLLM) <!-- 12-23 -->

- [**EmbodiedGPT: Vision-Language Pre-Training via Embodied Chain of Thought**](https://arxiv.org/abs/2305.15021) ![Paper](https://img.shields.io/badge/NIPS-CD5C5C) [![Star](https://img.shields.io/github/stars/EmbodiedGPT/EmbodiedGPT_Pytorch.svg?style=social&label=Star)](https://github.com/EmbodiedGPT/EmbodiedGPT_Pytorch) <!-- 09-23 -->

- [**CoT-VLA: Visual Chain-of-Thought Reasoning for Vision-Language-Action Models**](https://arxiv.org/abs/2503.22020) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2503.22020) <!-- 02-25 -->

- [**FantasyVLN: Unified Multimodal Chain-of-Thought Reasoning for Vision-Language Navigation**](https://arxiv.org/abs/2601.13976) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2601.13976) <!-- 01-26 -->

- [**AgentVLN: Towards Agentic Vision-and-Language Navigation**](https://arxiv.org/abs/2603.17670) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2603.17670) <!-- 03-26 -->


## Agentic System

- [**GTR-Turbo: Merged Checkpoint is Secretly a Free Teacher for Agentic VLM Training**](https://arxiv.org/abs/2512.13043) [![Paper](https://img.shields.io/badge/CVPR-8A2BE2)](https://arxiv.org/abs/2512.13043) <!-- 12-25 -->

- [**GTR: Guided Thought Reinforcement Prevents Thought Collapse in RL-based VLM Agent Training**](https://arxiv.org/abs/2503.08525) [![Paper](https://img.shields.io/badge/ICCV-00CED1)](https://arxiv.org/abs/2503.08525) <!-- 03-25 -->

- [**SmartAgent: Chain-of-User-Thought for Embodied Personalized Agent in Cyber World**](https://arxiv.org/abs/2412.07472) ![Paper](https://img.shields.io/badge/arxiv-b22222) [![Star](https://img.shields.io/github/stars/tsinghua-fib-lab/SmartAgent.svg?style=social&label=Star)](https://github.com/tsinghua-fib-lab/SmartAgent) <!-- 02-25 -->


- [**DreamFactory: Pioneering Multi-Scene Long Video Generation with a Multi-Agent Framework**](https://arxiv.org/abs/2408.11788) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2408.11788)   <!-- 08-24 -->

- [**You Only Look at Screens: Multimodal Chain-of-Action Agents**](https://arxiv.org/abs/2309.11436) ![Paper](https://img.shields.io/badge/ACL-191970) [![Star](https://img.shields.io/github/stars/cooelf/Auto-GUI.svg?style=social&label=Star)](https://github.com/cooelf/Auto-GUI) <!-- 06-24 -->

- [**VideoAgent: Long-form Video Understanding with Large Language Model as Agent**](https://arxiv.org/abs/2403.10517) ![Paper](https://img.shields.io/badge/ECCV-1e90ff) [![Star](https://img.shields.io/github/stars/wxh1996/VideoAgent.svg?style=social&label=Star)](https://github.com/wxh1996/VideoAgent) <!-- 03-24 -->


- [**OpenManus: An open-source framework for building general AI agents**](https://github.com/henryalps/OpenManus)

- [**RIG: Synergizing Reasoning and Imagination in End-to-End Generalist Policy**](https://arxiv.org/pdf/2503.24388)

- [**Web-CogReasoner: Towards Knowledge-Induced Cognitive Reasoning for Web Agents**](https://gnonymous.github.io/Web-CogReasoner) ![Paper](https://img.shields.io/badge/arxiv-b22222) [![Star](https://img.shields.io/github/stars/gnonymous/Web-CogReasoner.svg?style=social&label=Star)](https://github.com/gnonymous/Web-CogReasoner)

- [**Socratic Questioning: Learn to Self-guide Multimodal Reasoning in the Wild**](https://arxiv.org/abs/2501.02964) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2501.02964) <!-- 02-25 -->


## Autonomous Driving

- [**Sce2DriveX: A Generalized MLLM Framework for Scene-to-Drive Learning**](https://arxiv.org/abs/2502.14917) ![Paper](https://img.shields.io/badge/arxiv-b22222) <!-- 02-25 -->

- [**PKRD-CoT: A Unified Chain-of-thought Prompting for Multi-Modal Large Language Models in Autonomous Driving**](https://arxiv.org/abs/2412.02025) ![Paper](https://img.shields.io/badge/arxiv-b22222) <!-- 12-24 -->

- [**Learning Autonomous Driving Tasks via Human Feedbacks with Large Language Models**](https://aclanthology.org/2024.findings-emnlp.287/) ![Paper](https://img.shields.io/badge/EMNLP-191970) <!-- 11-24 -->

- [**Reason2Drive: Towards Interpretable and Chain-based Reasoning for Autonomous Driving**](https://arxiv.org/abs/2312.03661) ![Paper](https://img.shields.io/badge/arxiv-b22222) [![Star](https://img.shields.io/github/stars/fudan-zvg/Reason2Drive.svg?style=social&label=Star)](https://github.com/fudan-zvg/Reason2Drive) <!-- 07-24 -->

- [**Receive, Reason, and React: Drive as You Say with Large Language Models in Autonomous Vehicles**](https://arxiv.org/abs/2310.08034) ![Paper](https://img.shields.io/badge/arxiv-b22222)  <!-- 12-24 -->

- [**DriveCoT: Integrating Chain-of-Thought Reasoning with End-to-End Driving**](https://arxiv.org/abs/2403.16996) ![Paper](https://img.shields.io/badge/arxiv-b22222)  <!-- 03-24 -->

- [**FutureSightDrive: Thinking Visually with Spatio-Temporal CoT for Autonomous Driving**](https://github.com/MIV-XJTU/FSDrive)

- [**CoT-Drive: Efficient Motion Forecasting for Autonomous Driving with LLMs and Chain-of-Thought Prompting**](https://arxiv.org/abs/2503.07234) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2503.07234) <!-- 01-25 -->

- [**DriveLMM-o1: A Step-by-Step Reasoning Dataset and Large Multimodal Model for Driving Scenario Understanding**](https://arxiv.org/abs/2503.10621) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2503.10621) <!-- 03-25 -->

- [**DriveAgent-R1: Advancing VLM-based Autonomous Driving with Active Perception and Hybrid Thinking**](https://arxiv.org/abs/2507.20879) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2507.20879) <!-- 07-25 -->


## Medical and Healthcare

- [**MedVLM-R1: Incentivizing Medical Reasoning Capability of Vision-Language Models (VLMs) via Reinforcement Learning**](https://arxiv.org/abs/2502.19634) ![Paper](https://img.shields.io/badge/arxiv-b22222) <!-- 02-25 -->

- [**MedCoT: Medical Chain of Thought via Hierarchical Expert**](https://aclanthology.org/2024.emnlp-main.962/) ![Paper](https://img.shields.io/badge/EMNLP-191970) [![Star](https://img.shields.io/github/stars/JXLiu-AI/MedCoT.svg?style=social&label=Star)](https://github.com/JXLiu-AI/MedCoT) <!-- 12-24 -->

- [**Interpretable Video based Stress Detection with Self-Refine Chain-of-thought Reasoning**](https://arxiv.org/abs/2410.09449) ![Paper](https://img.shields.io/badge/arxiv-b22222)  <!-- 11-24 -->


- [**TI-PREGO: Chain of Thought and In-Context Learning for Online Mistake Detection in PRocedural EGOcentric Videos**](https://arxiv.org/abs/2411.02570) ![Paper](https://img.shields.io/badge/arxiv-b22222)  <!-- 11-24 -->


- [**Open Set Video HOI detection from Action-centric Chain-of-Look Prompting**](https://openaccess.thecvf.com/content/ICCV2023/papers/Xi_Open_Set_Video_HOI_detection_from_Action-Centric_Chain-of-Look_Prompting_ICCV_2023_paper.pdf) ![Paper](https://img.shields.io/badge/ICCV-00CED1) <!-- 02-23 -->

- **VILA-M3: Enhancing Vision-Language Models with Medical Expert Knowledge** <!-- TODO: add arXiv URL --> <!-- 01-25 -->

- [**S-Chain: Structured Visual Chain-of-Thought For Medicine**](https://arxiv.org/abs/2510.22728) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2510.22728) <!-- 10-25 -->

- [**M3CoTBench: Benchmark Chain-of-Thought of MLLMs in Medical Image Understanding**](https://arxiv.org/abs/2601.08758) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2601.08758) <!-- 01-26 -->

- **TumorChain: Interleaved Multimodal Chain-of-Thought Reasoning for Traceable Cancer Diagnosis** <!-- TODO: add arXiv URL --> <!-- 26 -->


## Social and Human
- [**Chain-of-Exemplar: Enhancing Distractor Generation for Multimodal Educational Question Generation**](https://aclanthology.org/2024.acl-long.432/) ![Paper](https://img.shields.io/badge/ACL-191970) [![Star](https://img.shields.io/github/stars/Luohh5/Chain-of-Exemplar.svg?style=social&label=Star)](https://github.com/Luohh5/Chain-of-Exemplar)  <!-- 08-24 -->

- [**X-Reflect: Cross-Reflection Prompting for Multimodal Recommendation**](https://arxiv.org/abs/2408.15172) ![Paper](https://img.shields.io/badge/arxiv-b22222) <!-- 08-24 -->

- [**Multimodal PEAR Chain-of-Thought Reasoning for Multimodal Sentiment Analysis**](https://dl.acm.org/doi/10.1145/3672398) ![Paper](https://img.shields.io/badge/TMCCA-b22222)  <!-- 09-24 -->


- [**Chain of Empathy: Enhancing Empathetic Response of Large Language Models Based on Psychotherapy Models**](https://arxiv.org/abs/2311.04915) ![Paper](https://img.shields.io/badge/arxiv-b22222)  <!-- 09-24 -->

- [**Chain-of-Thought Prompting for Demographic Inference with Large Multimodal Models**](https://arxiv.org/abs/2405.15687) ![Paper](https://img.shields.io/badge/arxiv-b22222)  <!-- 09-24 -->

- **PanoSent: A Panoptic Sextuple Extraction Benchmark for Multimodal Conversational Aspect-based Sentiment Analysis** <!-- TODO: add arXiv URL --> <!-- 06-24 -->


## Multimodal Generation

- [**GoT: Unleashing Reasoning Capability of Multimodal Large Language Model for Visual Generation and Editing**](https://arxiv.org/abs/2503.10639) ![Paper](https://img.shields.io/badge/arxiv-b22222) [![Star](https://img.shields.io/github/stars/rongyaofang/GoT.svg?style=social&label=Star)](https://github.com/rongyaofang/GoT)  <!-- 03-25 -->

- [**Can We Generate Images with CoT? Let's Verify and Reinforce Image Generation Step by Step**](https://arxiv.org/abs/2501.13926) ![Paper](https://img.shields.io/badge/CVPR-8A2BE2) [![Star](https://img.shields.io/github/stars/ZiyuGuo99/Image-Generation-CoT.svg?style=social&label=Star)](https://github.com/ZiyuGuo99/Image-Generation-CoT)  <!-- 01-25 -->

- [**Mastering Text-to-Image Diffusion: Recaptioning, Planning, and Generating with Multimodal LLMs**](https://arxiv.org/abs/2405.15687) ![Paper](https://img.shields.io/badge/ICML-FF7F50)  [![Star](https://img.shields.io/github/stars/YangLing0818/RPG-DiffusionMaster.svg?style=social&label=Star)](https://github.com/YangLing0818/RPG-DiffusionMaster)<!-- 05-24 -->

- [**L3GO: Language Agents with Chain-of-3D-Thoughts for Generating Unconventional Objects**](https://arxiv.org/abs/2402.09052) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2402.09052)    <!-- 02-24 --> 

- [**3D-PreMise: Can Large Language Models Generate 3D Shapes with Sharp Features and Parametric Control?**](https://arxiv.org/abs/2401.06437) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2401.06437)    <!-- 02-24 --> 

---

- [**Spatial Chain-of-Thought: Bridging Understanding and Generation Models for Spatial Reasoning**](https://arxiv.org/abs/2602.11980) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2602.11980) <!-- 02-26 -->

- [**EndoCoT: Scaling Endogenous Chain-of-Thought Reasoning in Diffusion Models**](https://arxiv.org/abs/2603.12252) [![Paper](https://img.shields.io/badge/arXiv-b22222)](https://arxiv.org/abs/2603.12252) <!-- 03-26 -->

- **Thinking Diffusion: Penalize and Guide Visual-Grounded Reasoning in Diffusion Multimodal LLMs** <!-- TODO: add arXiv URL --> <!-- 26 -->


# 🚀 Useful Links
### Survey
- [From System 1 to System 2: A Survey of Reasoning Large Language Models](https://arxiv.org/abs/2502.17419)

- [Rethinking External Slow-Thinking: From Snowball Errors to Probability of Correct Reasoning](https://arxiv.org/abs/2501.15602)

- [Towards Reasoning Era: A Survey of Long Chain-of-Thought for Reasoning Large Language Models](https://arxiv.org/abs/2503.09567)


---
# ❤️ Citation
> We would be honored if this work could assist you, and greatly appreciate it if you could consider starring and citing it:
```
@article{wang2025multimodal,
  title={Multimodal chain-of-thought reasoning: A comprehensive survey},
  author={Wang, Yaoting and Wu, Shengqiong and Zhang, Yuecheng and Yan, Shuicheng and Liu, Ziwei and Luo, Jiebo and Fei, Hao},
  journal={arXiv preprint arXiv:2503.12605},
  year={2025}
}
```

<!--title - arxiv_html - paper_icon - github-->
---
# ⭐️ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=yaotingwangofficial/Awesome-MCoT&type=Date)](https://star-history.com/#yaotingwangofficial/Awesome-MCoT&Date)


