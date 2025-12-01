import json
import torch
import numpy as np
import cv2
from PIL import Image 
from torch.utils.data import Dataset, DataLoader
from transformers import (
    TrainingArguments,
    Trainer,
    AutoProcessor,
    Qwen3VLForConditionalGeneration  
)
from peft import LoraConfig, get_peft_model
import torchvision.ops as ops
from copy import deepcopy
from tqdm import tqdm
import os
import torch.nn.functional as F



# ======================
# 1. ROI坐标提取工具函数
# ======================
def extract_roi_coords(image_path):
    """提取归一化ROI坐标，无ROI时返回None"""
    try:
        img = cv2.imread(image_path)
        if img is None:
            return None
        
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lower_green = np.array([35, 50, 50])
        upper_green = np.array([85, 255, 255])
        mask = cv2.inRange(hsv, lower_green, upper_green)
        
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)
        img_h, img_w = img.shape[:2]
        
        return [
            x / img_w,
            y / img_h,
            (x + w) / img_w,
            (y + h) / img_h
        ]
    except Exception as e:
        print(f"ROI提取失败: {e}")
        return None

# ======================
# 2. 数据集预处理
# ======================
def preprocess_dataset(raw_data_path, image_dir, output_path):
    """预处理数据集，添加ROI坐标和目标诊断文本"""
    with open(raw_data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    processed = []
    for item in tqdm(data, desc="预处理数据集"):
        # 获取图像完整路径
        img_name = item["images"][0].split("/")[-1]
        img_path = os.path.join(image_dir, img_name)
        
        # 提取ROI
        roi_coords = extract_roi_coords(img_path)
        if roi_coords is None:
            continue
        
        # 提取诊断文本
        try:
            diag_text = item["messages"][1]["content"]["extractions"]["Clinical Diagnosis Tips"]
        except (KeyError, TypeError, IndexError):
            continue
        
        # 添加新字段
        item["roi_coords"] = roi_coords
        item["target_diag"] = diag_text
        processed.append(item)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(processed, f, indent=2, ensure_ascii=False)
    print(f"✅ 预处理完成! 保留 {len(processed)}/{len(data)} 个样本")
    return processed

# ======================
# 3. 自定义Dataset类 (修正版)
# ======================
class MedDataset(Dataset):
    def __init__(self, data, processor, image_dir):
        self.data = data
        self.processor = processor
        self.image_dir = image_dir
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        img_path = os.path.join(self.image_dir, item["images"][0].split("/")[-1])
        
        # 读取并转换为RGB格式
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 转换为PIL图像
        image_pil = Image.fromarray(image)
        
        # 获取原始用户查询和诊断文本
        user_query = item["messages"][0]["content"]
        target_diag = item["target_diag"]
        
     
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": f"{user_query}\nFocus on the region of interest."}
                ]
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": target_diag}
                ]
            }
        ]
        
        # 使用processor的apply_chat_template方法格式化对话
        text = self.processor.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=False
        )
        
        # 处理多模态输入
        inputs = self.processor(
            images=image_pil,
            text=text,
            padding="max_length",
            max_length=1024,
            truncation=True,
            return_tensors="pt"
        )
        
 
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor) and v.dim() > 0:
                # 如果是batch维度为1的张量，移除batch维度
                if v.dim() > 1 and v.shape[0] == 1:
                    inputs[k] = v.squeeze(0)
                # 特别处理image_grid_thw - 它应该是[3]形状，不是[1, 3]
                elif k == "image_grid_thw" and v.dim() == 2 and v.shape[0] == 1:
                    inputs[k] = v.squeeze(0)
        
        # 添加ROI坐标
        inputs["roi_coords"] = torch.tensor(item["roi_coords"], dtype=torch.float32)
        inputs["target_diag"] = target_diag
        
        return inputs

# ======================
# 4. 模型改造 (重构版：空间注意力 + 自适应权重)
# ======================
class SpatialAttentionPooling(torch.nn.Module):
    """简单的空间注意力聚合层"""
    def __init__(self, hidden_size):
        super().__init__()
        self.attn = torch.nn.Sequential(
            torch.nn.Linear(hidden_size, 512),
            torch.nn.Tanh(),
            torch.nn.Linear(512, 1),
            torch.nn.Softmax(dim=1)
        )

    def forward(self, hidden_states):
        # hidden_states: [Batch, Seq_Len, Hidden]
        # weights: [Batch, Seq_Len, 1]
        weights = self.attn(hidden_states)
        # context: [Batch, Hidden]
        context = torch.sum(hidden_states * weights, dim=1)
        return context

class Qwen3VLMultiTask(torch.nn.Module):
    def __init__(self, base_model, hidden_size=2048):
        super().__init__()
        self.base_model = base_model
        
        # 1. 改进：引入空间注意力池化，替代简单的 hidden_states[:, 0]
        self.spatial_pooler = SpatialAttentionPooling(hidden_size)
        
        # 2. 改进：定义可学习的损失权重参数 (Log Variance)
        # 初始化为0，对应权重 exp(0)=1
        self.loss_log_vars = torch.nn.Parameter(torch.zeros(3))
        
        self.task_heads = torch.nn.ModuleDict({
            "roi_head": torch.nn.Sequential(
                torch.nn.Linear(hidden_size, 512),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.1), # 增加Dropout防止过拟合
                torch.nn.Linear(512, 4)
            ),
            "match_head": torch.nn.Sequential(
                torch.nn.Linear(hidden_size, 256),
                torch.nn.ReLU(),
                torch.nn.Linear(256, 1)
            )
        })
    
    def forward(self, pixel_values, input_ids, attention_mask, image_grid_thw=None, labels=None, **kwargs):
        device = pixel_values.device
        
        # 基础模型前向传播
        outputs = self.base_model(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            image_grid_thw=image_grid_thw,
            labels=labels,
            output_hidden_states=True,
            return_dict=True
        )
        
        # 提取特征：使用 Attention Pooling 聚合整个序列的信息
        # Qwen-VL 的 hidden_states 包含了图像和文本的混合序列
        last_hidden_state = outputs.hidden_states[-1] 
        pooled_features = self.spatial_pooler(last_hidden_state)
        
        # 任务头预测
        roi_preds = self.task_heads["roi_head"](pooled_features)
        match_logits = self.task_heads["match_head"](pooled_features).squeeze(-1)
        
        return {
            "lm_outputs": outputs,
            "roi_preds": roi_preds,
            "match_logits": match_logits,
            "loss_weights": self.loss_log_vars # 将权重传出给 Trainer
        }
    
# ======================
# 5. 模型改造 (重构版：空间注意力 + 自适应权重)
# ======================
class MedDataCollator:
    def __init__(self, processor, negative_ratio=0.3):
        self.processor = processor
        self.negative_ratio = negative_ratio
        # 获取 Qwen 的特殊 token ID，用于定位 answer 开始的位置
        # Qwen2/2.5/VL 的 chat template 通常结构为: 
        # <|im_start|>user...<|im_start|>assistant\n
        # 我们需要找到 <|im_start|>assistant 的位置
        self.im_start_token_id = processor.tokenizer.encode("<|im_start|>", add_special_tokens=False)[0]
        self.im_end_token_id = processor.tokenizer.encode("<|im_end|>", add_special_tokens=False)[0]
    
    def __call__(self, features):
        input_ids = [f["input_ids"] for f in features]
        attention_mask = [f["attention_mask"] for f in features]
        
        labels = []
        for i, (ids, mask) in enumerate(zip(input_ids, attention_mask)):
            label = ids.clone()
            
            # --- 【核心修复】Mask 掉 User 输入和 Image Tokens ---
            # 逻辑：找到 '<|im_start|>assistant' 所在的位置，将之前的所有 label 设为 -100
            
            # 1. 先把 Padding 部分设为 -100
            label = label.masked_fill(mask == 0, -100)
            
            # 2. 寻找 Assistant 的起始位置
            # Qwen 的 token 序列通常包含多个 <|im_start|> (system, user, assistant)
            # 我们找到最后一个 <|im_start|> 通常就是 assistant 的开始
            
            # 将 tensor 转为 list 以便查找
            ids_list = ids.tolist()
            try:
                # 找到所有 <|im_start|> 的索引
                start_indices = [idx for idx, val in enumerate(ids_list) if val == self.im_start_token_id]
                
                if len(start_indices) > 0:
                    # 最后一个 <|im_start|> 对应 assistant
                    assistant_start_idx = start_indices[-1]
                    
                    # 再往后找几个 token 也就是 "\n" 或者 content 开始的地方
                    # 简单起见，从 assistant_start_idx + 2 开始保留 (跳过 <|im_start|> 和 assistant 对应的token)
                    # 你可以打印 ids[assistant_start_idx:assistant_start_idx+5] 来调试确切偏移量
                    # 这里保守加 2，通常 Qwen 是 [151644, 77091, 198] (<|im_start|>, assistant, \n)
                    ignore_until = assistant_start_idx + 2 
                    
                    # 将 Assistant 回答之前的所有 token 设为 -100 (忽略 Loss)
                    label[:ignore_until] = -100
                else:
                    # 如果找不到（极其罕见），就全 Mask 掉防止报错
                    print(f"Warning: No <|im_start|> found in sample {i}")
                    label[:] = -100
                    
            except ValueError:
                label[:] = -100
            
            labels.append(label)
            
        # --- 下面是原来的负样本和堆叠逻辑 (保持不变) ---
        pixel_values = [f["pixel_values"] for f in features]
        roi_coords = [torch.tensor(f["roi_coords"], dtype=torch.float32) for f in features]
        match_labels = torch.ones(len(features), dtype=torch.float32)
        
        if len(features) > 1:
            indices = torch.randperm(len(features))
            num_negatives = int(len(features) * self.negative_ratio)
            neg_indices = indices[:num_negatives]
            
            for idx in neg_indices:
                replace_idx = (idx + 1) % len(features)
                pixel_values[idx] = features[replace_idx]["pixel_values"]
                match_labels[idx] = 0.0
                # 负样本不应该计算文本生成 Loss，全设为 -100
                labels[idx] = torch.full_like(labels[idx], -100)
                roi_coords[idx] = torch.tensor([-1.0, -1.0, -1.0, -1.0]) 

        padded = self.processor.tokenizer.pad(
            {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels},
            padding=True, return_tensors="pt"
        )
        
        if pixel_values[0].dim() == 3:
            padded["pixel_values"] = torch.stack(pixel_values)
        else:
            padded["pixel_values"] = torch.cat([pv.unsqueeze(0) for pv in pixel_values], dim=0)
            
        if "image_grid_thw" in features[0]:
            grid_thws = [f["image_grid_thw"] for f in features]
            processed_grids = []
            for i, grid in enumerate(grid_thws):
                if grid.dim() == 1: processed_grids.append(grid.unsqueeze(0))
                else: processed_grids.append(grid)
            padded["image_grid_thw"] = torch.cat(processed_grids, dim=0)
            
        padded["roi_coords"] = torch.stack(roi_coords)
        padded["match_labels"] = match_labels
        
        return padded
# ======================
# 6. 自定义Trainer (重构版：自适应Loss + 函数补全)
# ======================
import torch.nn.functional as F

# 补全缺失的 Loss 函数
def roi_loss(pred, target):
    # 如果 target 是全 -1 (负样本)，则忽略该 loss
    mask = (target[:, 0] != -1.0)
    if not mask.any():
        return torch.tensor(0.0, device=pred.device, requires_grad=True)
    return F.smooth_l1_loss(pred[mask], target[mask])

def match_loss(pred, target):
    # 二元交叉熵 Loss
    return F.binary_cross_entropy_with_logits(pred, target)

class MultiTaskTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # 分离标签
        labels = inputs.pop("labels", None)
        roi_coords = inputs.pop("roi_coords", None)
        match_labels = inputs.pop("match_labels", None)
        
        # 前向传播 (传入 labels 以便 base model 计算 LM loss)
        outputs = model(**inputs, labels=labels)
        
        # 1. 获取各个任务的原始 Loss
        # ROI Loss
        l_roi = roi_loss(outputs["roi_preds"], roi_coords)
        
        # Match Loss
        l_match = match_loss(outputs["match_logits"], match_labels)
        
        # LM Loss (文本生成)
        lm_outputs = outputs["lm_outputs"]
        l_lm = lm_outputs.loss if lm_outputs.loss is not None else torch.tensor(0.0, device=l_roi.device)
        
        # 2. 自适应加权计算
        # 获取可学习的 log_vars (对应 log(sigma^2))
        # outputs["loss_weights"] 来自模型中的 self.loss_log_vars
        log_vars = outputs["loss_weights"] 
        
        # 权重公式: Loss = 1/(2*exp(s)) * L + s/2
        # s = log(sigma^2)
        
        precision_roi = torch.exp(-log_vars[0])
        loss_roi_weighted = 0.5 * precision_roi * l_roi + 0.5 * log_vars[0]
        
        precision_match = torch.exp(-log_vars[1])
        loss_match_weighted = 0.5 * precision_match * l_match + 0.5 * log_vars[1]
        
        precision_lm = torch.exp(-log_vars[2])
        loss_lm_weighted = 0.5 * precision_lm * l_lm + 0.5 * log_vars[2]
        
        # 总损失
        total_loss = loss_roi_weighted + loss_match_weighted + loss_lm_weighted
        
        return (total_loss, outputs) if return_outputs else total_loss

# ======================
# 7. 主训练流程 (DeepSpeed 修改版)
# ======================
if __name__ == "__main__":
    # 配置路径
    RAW_DATA_PATH = "raw_data.json"
    IMAGE_DIR = "mllm_data"
    PROCESSED_DATA_PATH = "processed_med_data.json"
    # 请确保路径正确，Windows路径在WSL/Linux下可能需要转换格式
    MODEL_PATH = "Qwen3-VL-2B-Instruct"
    
    # 1. 预处理数据集 (仅需执行一次)
    # 注意：在多卡分布式环境下，通常建议只让主进程(rank 0)进行数据预处理，或者提前处理好。
    if not os.path.exists(PROCESSED_DATA_PATH):
        preprocess_dataset(RAW_DATA_PATH, IMAGE_DIR, PROCESSED_DATA_PATH)
    
    # 2. 加载处理器
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    
    # 3. 加载基础模型
    # 【修改点 2】device_map 必须设为 None，不要手动 .to("cuda")
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        device_map=None,  # DeepSpeed 接管内存分配
        torch_dtype=torch.bfloat16, # 推荐使用 bf16
        _attn_implementation="flash_attention_2" # 如果安装了 flash-attn 库建议开启，否则删除此行
    )
    
    # 【修改点 3】开启梯度检查点 (Gradient Checkpointing)
    # 对于 12G 显存微调 VL 模型，这是必须开启的，否则必然 OOM
    base_model.gradient_checkpointing_enable() 

    # 4. 应用Lora
    lora_config = LoraConfig(
        r=8,
        lora_alpha=32,
        target_modules=[
            "self_attn.q_proj",
            "self_attn.v_proj",
            "mlp.gate_proj"
        ],
        lora_dropout=0.05,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_config)
    
    # 5. 添加多任务头
  
    actual_hidden_size = 2048
    
    model = Qwen3VLMultiTask(model, hidden_size=actual_hidden_size)
    
    # 【修改点 5】确保自定义参数参与梯度计算
    model.loss_log_vars.requires_grad = True
    for param in model.task_heads.parameters():
        param.requires_grad = True

    # 注意：千万不要在这里调用 model.to("cuda") !!!
    
    # 6. 加载数据集
    with open(PROCESSED_DATA_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    dataset = MedDataset(data, processor, IMAGE_DIR)
    
    # 7. 配置训练参数
    training_args = TrainingArguments(
        output_dir="./qwen3vl-med-finetune",
        per_device_train_batch_size=2, # 【建议】12G 显存建议从 2 开始尝试，如果 OOM 改为 1
        gradient_accumulation_steps=4, # 配合 batch_size 减小，增加累积步数
        learning_rate=2e-5,
        num_train_epochs=3,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_strategy="epoch",
        bf16=True,   # 【修改点 6】开启 BF16 (CUDA 12.8 支持)，比 fp16 更稳
        fp16=False,
        report_to="none",
        gradient_checkpointing=False, # 确保 Trainer 也知道开启了 checkpointing
        remove_unused_columns=False,
        # 【修改点 7】DeepSpeed 配置
        deepspeed="./ds_config.json", 
        ddp_find_unused_parameters=False # 自定义模型头通常需要关闭这个检查
    )
    
    # 8. 初始化训练器
    trainer = MultiTaskTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=MedDataCollator(processor),
    )
    
    # 9. 开始训练
    print("🚀 开始 DeepSpeed 分布式训练...")
    trainer.train()
    
    # 10. 保存模型
    trainer.save_model("./final_model")
    print("✅ 训练完成! 模型已保存至 ./final_model")
    
   