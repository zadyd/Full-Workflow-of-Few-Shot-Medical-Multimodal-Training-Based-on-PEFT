# Full-Workflow-of-Few-Shot-Medical-Multimodal-Training-Based-on-PEFT
This is a validation project developed primarily to reduce large model hallucinations and minimize the amount of fine-tuning data required. Current testing has demonstrated that it achieves the expected functionalities. We welcome everyone to discuss and share any suggestions for further improving the project.
Preface
Recently, we implemented multimodal SFT (Supervised Fine-Tuning) for Qwen3VL-2B using LLaMA Factory, with a dataset of 160,000 image-text pairs. The training took approximately 50 hours on two NVIDIA RTX 4070 GPUs. Upon careful analysis of the image-text correspondence patterns, we found that the underlying association logic between modalities is relatively clear. This led us to explore whether more targeted fine-tuning strategies—such as modifying loss functions, adding task-specific headers, and enhancing attention mechanisms—could accelerate model convergence and improve the accuracy of disease diagnosis. Consequently, this article presents our implementation of few-shot model training tailored to these objectives.
Hardware Specifications

    GPUs: 2 × NVIDIA RTX 4070 (12GB VRAM each)
    System Memory: 64GB
    Operating System: Ubuntu 24.04

Dataset
MedTrinity-25M
Core Approach
Our core idea revolves around task-specific modifications to the model, which can be summarized as follows:

    Enhance the model's attention on Region of Interest (ROI) areas in images and task-relevant segments in text;
    Modify the model's loss function to increase the weight of losses associated with ROI regions and disease-related text, while reducing the impact of irrelevant information;
    Minimize the required training data volume and accelerate learning efficiency;
    Achieve an end-to-end workflow of "interpretable precise localization → validation → diagnosis."
