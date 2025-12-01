import torch
import cv2
import numpy as np
from PIL import Image
from transformers import AutoProcessor, AutoConfig, Qwen3VLForConditionalGeneration 
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
import torch.nn.functional as F
import os

# ==========================================
# 1. 模型结构定义
# ==========================================
class SpatialAttentionPooling(torch.nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.attn = torch.nn.Sequential(
            torch.nn.Linear(hidden_size, 512),
            torch.nn.Tanh(),
            torch.nn.Linear(512, 1),
            torch.nn.Softmax(dim=1)
        )

    def forward(self, hidden_states):
        weights = self.attn(hidden_states)
        context = torch.sum(hidden_states * weights, dim=1)
        return context

class Qwen3VLMultiTask(torch.nn.Module):
    def __init__(self, base_model, hidden_size=2048):
        super().__init__()
        self.base_model = base_model
        
        print(f"🔧 初始化多任务头，使用的 Hidden Size: {hidden_size}")
        
        self.spatial_pooler = SpatialAttentionPooling(hidden_size)
        # 初始化 Loss 权重参数
        self.loss_log_vars = torch.nn.Parameter(torch.zeros(3))
        
        self.task_heads = torch.nn.ModuleDict({
            "roi_head": torch.nn.Sequential(
                torch.nn.Linear(hidden_size, 512),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.1), 
                torch.nn.Linear(512, 4)
            ),
            "match_head": torch.nn.Sequential(
                torch.nn.Linear(hidden_size, 256),
                torch.nn.ReLU(),
                torch.nn.Linear(256, 1)
            )
        })
    
    def forward(self, pixel_values, input_ids, attention_mask, image_grid_thw=None, **kwargs):
        outputs = self.base_model(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            image_grid_thw=image_grid_thw,
            output_hidden_states=True,
            return_dict=True
        )
        
        last_hidden_state = outputs.hidden_states[-1] 
        pooled_features = self.spatial_pooler(last_hidden_state)
        
        roi_preds = self.task_heads["roi_head"](pooled_features)
        match_logits = self.task_heads["match_head"](pooled_features).squeeze(-1)
        
        return roi_preds, match_logits

# ==========================================
# 2. 辅助函数：自动探测 Hidden Size
# ==========================================
def get_real_hidden_size(model, default=2048):
    try:
        # 1. 尝试从 config 获取
        config = model.config
        if hasattr(config, "hidden_size"): return config.hidden_size
        if hasattr(config, "text_config") and hasattr(config.text_config, "hidden_size"):
            return config.text_config.hidden_size
            
        # 2. 暴力探测：检查第一层 Linear 权重
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        for name, module in base.named_modules():
            # 查找 Qwen 的 transformer blocks
            if ("layers.0" in name or "blocks.0" in name) and isinstance(module, torch.nn.Linear):
                print(f"🕵️ 自动探测 Hidden Size: {module.in_features} (来自 {name})")
                return module.in_features
    except Exception as e:
        print(f"⚠️ 探测失败: {e}")
    
    print(f"⚠️ 使用默认 Hidden Size: {default}")
    return default

# ==========================================
# 3. 模型加载器 (包含类型转换修复)
# ==========================================
def load_finetuned_model(base_model_path, finetuned_weights_path, device="cuda"):
    print(f"🚀 正在加载基座模型: {base_model_path}")
    
    processor = AutoProcessor.from_pretrained(base_model_path, trust_remote_code=True)
    
    # 1. 加载基座 (BFloat16)
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        device_map="cpu", 
        trust_remote_code=True,
        _attn_implementation="flash_attention_2"
    )
    
    print("🛠️ 正在构建 LoRA 结构...")
    lora_config = LoraConfig(
        r=8,
        lora_alpha=32,
        target_modules=["self_attn.q_proj", "self_attn.v_proj", "mlp.gate_proj"], 
        lora_dropout=0.05,
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_config)
    
    # 2. 获取维度并构建多任务外壳
    hidden_size = get_real_hidden_size(peft_model, default=2048)
    model = Qwen3VLMultiTask(peft_model, hidden_size=hidden_size)
    
    # 3. 加载权重
    print(f"📥 正在加载微调权重: {finetuned_weights_path}")
    if os.path.exists(finetuned_weights_path):
        state_dict = load_file(finetuned_weights_path)
        model.load_state_dict(state_dict, strict=False)
        print(f"✅ 权重加载完毕.")
    else:
        raise FileNotFoundError(f"找不到权重文件: {finetuned_weights_path}")

    # ========================================================
    # 【核心修复】强制将整个模型（含自定义头）转为 BFloat16
    # 解决 "mat1 and mat2 must have the same dtype" 错误
    # ========================================================
    print("🔄 正在将模型转换为 BFloat16...")
    model.to(dtype=torch.bfloat16)
    
    # 最后移动到 GPU
    model.to(device)
    model.eval()
    return model, processor

# ==========================================
# 4. 推理主函数
# ==========================================
def run_inference(model, processor, image_path, prompt_text, device="cuda"):
    if not os.path.exists(image_path):
        print(f"❌ 错误: 图片不存在 {image_path}")
        return
        
    image_cv = cv2.imread(image_path)
    if image_cv is None:
        print(f"❌ 无法读取图片: {image_path}")
        return

    image_pil = Image.fromarray(cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB))
    h, w = image_pil.size[1], image_pil.size[0]

    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": f"{prompt_text}\nFocus on the region of interest."}
            ]
        }
    ]
    
    text_prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
    inputs = processor(images=image_pil, text=text_prompt, return_tensors="pt")
    
    # 确保输入数据也在正确的设备上
    inputs = {k: v.to(device) for k, v in inputs.items()}
    # 确保图像 tensor 也是 bf16
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

    # ---------------------------
    # A. 文本生成
    # ---------------------------
    print("✍️ 正在生成文本诊断...")
    with torch.no_grad():
        generated_ids = model.base_model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=False
        )
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

    # ---------------------------
    # B. ROI 与 匹配度预测
    # ---------------------------
    print("🔍 正在预测 ROI 区域...")
    with torch.no_grad():
        roi_pred, match_logit = model(
            pixel_values=inputs["pixel_values"],
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            image_grid_thw=inputs.get("image_grid_thw", None)
        )
        
        roi_norm = roi_pred.cpu().float().numpy()[0]
        roi_norm = np.clip(roi_norm, 0, 1)
        x1, y1, x2, y2 = (
            int(roi_norm[0] * w), int(roi_norm[1] * h),
            int(roi_norm[2] * w), int(roi_norm[3] * h)
        )
        match_score = torch.sigmoid(match_logit).cpu().item()

    # ---------------------------
    # C. 可视化
    # ---------------------------
    result_img = image_cv.copy()
    cv2.rectangle(result_img, (x1, y1), (x2, y2), (0, 255, 0), 3)
    label = f"Conf: {match_score:.2f}"
    
    # 绘制背景框
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(result_img, (x1, y1 - 25), (x1 + tw + 10, y1), (0, 255, 0), -1)
    cv2.putText(result_img, label, (x1 + 5, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    
    save_path = "inference_result.jpg"
    cv2.imwrite(save_path, result_img)
    
    print("\n" + "="*40)
    print(f"🤖 诊断结果: \n{output_text}")
    print(f"📐 ROI 坐标: [{x1}, {y1}, {x2}, {y2}]")
    print(f"📊 匹配分数: {match_score:.4f}")
    print(f"🖼️ 结果已保存至: {save_path}")
    print("="*40 + "\n")

if __name__ == "__main__":
    BASE_MODEL_DIR = "./Qwen3-VL-2B-Instruct"  
    WEIGHTS_PATH = "./final_model/model.safetensors"
    TEST_IMAGE = "mllm_data/7d69e5ba-1b5c-11ef-ab67-000066532ca8.jpg"
    TEST_QUERY = "Describe the abnormality in the ultrasound image."
    
    # 自动找图
    if not os.path.exists(TEST_IMAGE):
        import glob
        potential = glob.glob("./mllm_data/*.jpg") + glob.glob("./mllm_data/*.png")
        if potential: 
            TEST_IMAGE = potential[0]
            print(f"⚠️ 自动使用图片: {TEST_IMAGE}")

    model, processor = load_finetuned_model(BASE_MODEL_DIR, WEIGHTS_PATH)
    run_inference(model, processor, TEST_IMAGE, TEST_QUERY)