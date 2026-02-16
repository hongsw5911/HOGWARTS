# SOCD
This repository is the official implementation of “HOGWARTS: Mitigating Object Hallucination in Large Vision-Language Models via Reducing Inter-Class Semantic Similarity”

# Abstract
How can we mitigate Large Vision-Language Models (LVLMs)' mention of object classes absent from a given image?
LVLMs demonstrate exceptional performance in vision--language understanding.
However, LVLMs are precluded from reliable deployment in real-world applications due to Object Hallucination (OH), where models generate responses that include object classes absent from the image.
Addressing this issue is imperative as mentioning non-existent objects adversely affects many downstream tasks such as image captioning and visual reasoning.
Nonetheless, mitigating OH remains challenging as LVLMs rely on the statistical bias learned during training rather than grounding their responses on the visual evidence in the image.
In addition, input characteristics that compel LVLMs to rely more heavily on such statistical bias further complicate the OH mitigation problem by making LVLMs less visually grounded.


In this paper, we propose HOGWARTS, a training-free de-hallucination method that alleviates the impact of input characteristics that amplify statistical bias.
% The main idea of the proposed method is motivated by the observation that higher inter-class semantic similarity within input exacerbates LVLMs' statistical bias.
Extensive experiments demonstrate that HOGWARTS substantially reduces OH across multiple benchmarks, achieving up to 40.1\% reduction in OH.

# Datasets

We use the following datasets to evaluate SOCD.

| Dataset | Type | Source |
|--------|------|--------|
| **MSCOCO** | Real-world | <https://cocodataset.org/#home> |
| **Objects365** | Real-world | <https://www.objects365.org/overview.html> |
| **Visual Genome** | Real-world | <https://visualgenome.org/home> |
