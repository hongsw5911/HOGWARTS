# HOGWARTS: Mitigating Object Hallucination in Large Vision-Language Models via Reducing Inter-Class Semantic Similarity

This repository is the implementation of **HOGWARTS: Mitigating Object Hallucination in Large Vision-Language Models via Reducing Inter-Class Semantic Similarity**.

<p align="center">
  <img width="100%" src="./overview.png" alt="HOGWARTS Overview">
</p>

## Abstract📌
How can we mitigate Large Vision-Language Models (LVLMs)' mention of object classes absent from a given image?
LVLMs demonstrate exceptional performance in vision--language understanding.
However, LVLMs are precluded from reliable deployment in real-world applications due to object hallucination, where models generate responses that include object classes absent from the image.
Addressing this issue is imperative as mentioning non-existent objects adversely affects many downstream tasks such as image captioning and visual reasoning.
Nonetheless, mitigating the hallucination remains challenging as LVLMs rely on the statistical bias learned during training rather than grounding their responses on the visual evidence in the image.
In addition, input characteristics that compel LVLMs to rely more heavily on such statistical bias further complicate the mitigation problem by making LVLMs less visually grounded.

In this paper, we propose HOGWARTS, an accurate training-free de-hallucination method that alleviates the impact of input characteristics which amplify statistical bias.
Extensive experiments demonstrate that HOGWARTS substantially reduces object hallucination across multiple benchmarks, achieving up to 40.1\% hallucination reduction.


## Requirements 📋

Ensure you have Python installed (recommended Python 3.10+).  
The required packages are:

```txt
torch>=2.1.0
torchvision>=0.16.0
transformers>=4.52.0
accelerate>=0.33.0
huggingface_hub>=0.23.0
tokenizers>=0.20.0
safetensors>=0.4.0
timm>=0.9.16
numpy>=1.24.0
Pillow>=10.0.0
scipy>=1.10.0
sentencepiece>=0.2.0
```

You can install all required dependencies using:

```bash
pip install -r requirements.txt
```

## Model Weights

Download `ram_plus_swin_large_14m.pth` from the official Recognize Anything repository 

Place it at:
- `src/models/ram/weights/ram_plus_swin_large_14m.pth`

## Dataset 📁

| Dataset | Source |
|---------|--------|
| MSCOCO | https://cocodataset.org/#home |
| Objects365 | https://www.objects365.org/overview.html |
| A-OKVQA | https://github.com/allenai/aokvqa |
| GQA | https://cs.stanford.edu/people/dorarad/gqa/download.html |
| Visual Genome | https://visualgenome.org/home |

## Usage 💻

To run the demo on GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python llava15_demo.py --device cuda:0 --dtype float16 --verbose true
```

## Code Structure 📂

- `llava15_demo.py`: Entry point for demo execution.
- `requirements.txt`: Dependency list.
- `src/images/`: Demo images.
- `src/models/bert-base-uncased/`: Local BERT tokenizer for RAM++.
- `src/models/ram/`: Local RAM package.
- `src/models/ram/weights/`: RAM++ checkpoint location (`ram_plus_swin_large_14m.pth`).
- `src/modules/decode.py`: Entropy-based weighted decoding.
- `src/modules/rampp_tags.py`: RAM++ model loading and tag extraction.
- `src/modules/cosine_rank.py`: Average class-pair cosine similarity ranking.
- `src/modules/sam3_mask.py`: SAM3 segmentation and blackout mask generation.
- `src/modules/pipeline.py`: End-to-end pipeline orchestration.
