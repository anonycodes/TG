import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from peft import get_peft_config, get_peft_model, LoraConfig, TaskType, PeftConfig, PeftModel
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
import os
import gc
# import wandb

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Set parameters
# wandb.init(project="parameter_finetuning", name="model_training_all_avg_seeds")

start_date = datetime(2012, 1, 1)
end_date = datetime(2016, 12, 1)
# time_steps = []
# while start_date < end_date:
#     time_steps.append(start_date.strftime("wmt_lm_%Y_%m"))
#     start_date += relativedelta(months=1)

date_list = []
current = start_date

while current <= end_date:
    if not (
        (current.year == 2012 and current.month == 8)  
        or (current.year == 2016 and current.month == 6)  
    ):
        date_list.append((current.year, current.month - 1))
    current += relativedelta(months=1)

time_steps = [f"wmt_lm_{year:04d}_{month:02d}" for year, month in date_list]

print(time_steps[:20]) 


seeds = [27, 35, 42, 52, 67]  # Different random seeds for variation
models = ["t5-small"]  # Process both t5-small and t5-large (LoRA enabled)
alpha = 0.90

for model_type in models:
    for seed in seeds:
        print(f"Processing for model {model_type} with seed {seed}")
        
        model_directory = f"./models_month_wmtlm_continual_{model_type}_seed_{seed}"
        model_dirs = [f"{model_directory}/{time_step}" for time_step in time_steps]
        output_directory = f"./models_avg_wmt_continual/models_all_{model_type}_seed_{seed}"
        os.makedirs(output_directory, exist_ok=True)

        def load_model(path, lora=False):
            if lora:
                config = PeftConfig.from_pretrained(path)
                model = AutoModelForSeq2SeqLM.from_pretrained(config.base_model_name_or_path)
                model = PeftModel.from_pretrained(model, path, config=config)
            else:
                model = AutoModelForSeq2SeqLM.from_pretrained(path).to(device).eval()
            return model

        use_lora = model_type == "t5-large"
        theta_avg = load_model(model_dirs[0], lora=use_lora)
        theta_avg.eval()
        count = 0

        for t, model_dir in enumerate(model_dirs[1:], start=1):
            print(f"Processing time step {time_steps[t]} for model {model_type} seed {seed}")
            
            current_model = load_model(model_dir, lora=use_lora)
            
            for param_avg, param_current in zip(theta_avg.parameters(), current_model.parameters()):
                param_avg.data.mul_(count).add_(param_current.data).div_(count + 1)

            count += 1
            print(f"Count: {count}")
            
            tokenizer = AutoTokenizer.from_pretrained(model_dir)
            save_path = f"{output_directory}/{time_steps[t]}"
            theta_avg.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)
            print(f"Saved theta_avg for {time_steps[t]} (model {model_type}, seed {seed}) to {save_path}")
            del current_model 
            torch.cuda.empty_cache()
            gc.collect()

print("Finished processing for all models and seeds!")
