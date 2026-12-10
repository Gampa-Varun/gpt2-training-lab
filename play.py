from transformers import GPT2LMHeadModel

model_hf = GPT2LMHeadModel.from_pretrained("gpt2") #original 124M model
sd_hf = model_hf.state_dict()

for k,v in sd_hf.items():
    print(k, v.shape)

trainable_params = sum(p.numel() for p in model_hf.parameters() if p.requires_grad)
print(f"{trainable_params:,}")  # 124,439,808

total_params = sum(p.numel() for p in model_hf.parameters())
print(f"{total_params:,}")  # 124,439,808