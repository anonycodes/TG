#!/usr/bin/env python3

import os
import time
import logging
import torch
import numpy as np

from datetime import datetime, timedelta
from datasets import load_dataset
from dateutil.relativedelta import relativedelta
import evaluate
import nltk
import csv  
import argparse
from itertools import chain

from transformers import (
    HfArgumentParser,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    T5ForConditionalGeneration,
    AutoModelForSeq2SeqLM,
    default_data_collator,
    set_seed,
)

from peft import get_peft_config, get_peft_model, LoraConfig, TaskType, PeftConfig, PeftModel

news_sum_eval_dir="./datasets/newsroom/summarization/dev/"
results_dir = "./alpha_results"
os.makedirs(results_dir, exist_ok=True)

class DataArgs:
    def __init__(self):
        self.validation_file = None
        self.ignore_pad_token_for_loss = True
        self.pad_to_max_length = False
        self.max_source_length = 128
        self.max_target_length = 128
        self.val_max_target_length = None
        self.num_beams = None
        self.preprocessing_num_workers = None
        self.overwrite_cache = False
        self.input_column_1 = "text"
        self.source_prefix_1 = "lm: "
        self.dataset_name = "KaiNylund/WMT-month-splits"
        # self.dataset_config_name = "KaiNylund/WMT-month-splits"
        
        self.max_eval_samples = None  
        self.lora = True


def get_training_args():
    """
    Minimal Seq2SeqTrainingArguments. Adjust as you see fit.
    """
    return Seq2SeqTrainingArguments(
        output_dir="./test_outputs",
        do_train=False,
        do_eval=True,
        predict_with_generate=True,
        per_device_eval_batch_size=2,
        generation_max_length=128,
        logging_strategy="no",  
    )



def evaluate_with_trainer(
    model,
    tokenizer,
    eval_dataset,
    data_args: DataArgs,
    training_args: Seq2SeqTrainingArguments,
    metric_key_prefix="eval"
):
    label_pad_token_id = -100 if data_args.ignore_pad_token_for_loss else tokenizer.pad_token_id
    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        label_pad_token_id=label_pad_token_id,
        pad_to_multiple_of=8 if training_args.fp16 else None,
    )

    # metric = evaluate.load("rouge")
    if data_args.lora:
        model = model.merge_and_unload()
        
    def compute_metrics_predict_with_generate(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        if data_args.ignore_pad_token_for_loss:
            # Replace -100 in the labels as we can't decode them.
            labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        # Some simple post-processing
        decoded_preds, decoded_labels = postprocess_text(decoded_preds, decoded_labels)

        accuracy = accuracy_metric(decoded_labels, decoded_preds)
        macro_f1 = f1_metric(decoded_labels, decoded_preds, average='macro')
        micro_f1 = f1_metric(decoded_labels, decoded_preds, average='micro')
        matthews_cc = matthews_corrcoef(decoded_labels, decoded_preds)
        result = {"accuracy": accuracy, "macro_f1" : macro_f1,
                  "micro_f1" : micro_f1, "matthews_corrcoef" : matthews_cc}
        if data_args.calculate_pearson:
            result["pearson_corr"] = pearsonr(decoded_labels, decoded_preds)
        if data_args.calculate_binary_f1:
            result["binary_f1"] = f1_metric(decoded_labels, decoded_preds)

        prediction_lens = [np.count_nonzero(pred != tokenizer.pad_token_id) for pred in preds]
        result["gen_len"] = np.mean(prediction_lens)
        result = {k: round(v, 4) for k, v in result.items()}
        return result
        
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=None,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=None,
        #  /compute_metrics if training_args.predict_with_generate else None,
    )

    metrics = None
    for attempt in range(5):
        try:
            metrics = trainer.evaluate(
                max_length=(
                    training_args.generation_max_length
                    if training_args.generation_max_length is not None
                    else data_args.val_max_target_length
                ),
                num_beams=(
                    data_args.num_beams
                    if data_args.num_beams is not None
                    else training_args.generation_num_beams
                ),
                metric_key_prefix="eval"
                # metric_key_prefix
            )
            break
        except Exception as e:
            print(f"Exception in evaluate: {e}; sleeping 60s.")
            time.sleep(60)
    
    max_eval_samples = data_args.max_eval_samples if data_args.max_eval_samples is not None else len(eval_dataset)
    metrics["eval_samples"] = min(max_eval_samples, len(eval_dataset))
        
    if metrics is None:
        metrics = {}
    return metrics


def build_predicted_model(
    model_tminus1_path: str,
    avg_tminus2_path: str,
    alpha: float,
    device: torch.device,
    lora: bool
):
    """
    predicted_model = alpha * theta_{t-1} + (1-alpha)* t5_small_avg{t-2}.
    """
    if lora:
        config = PeftConfig.from_pretrained(model_tminus1_path)
        model_tminus1 = AutoModelForSeq2SeqLM.from_pretrained(config.base_model_name_or_path)
        model_tminus1 = PeftModel.from_pretrained(model_tminus1, model_tminus1_path, config=config)
        model_tminus1.print_trainable_parameters()
        
        avg_config = PeftConfig.from_pretrained(avg_tminus2_path)
        model_avg_tminus2 = AutoModelForSeq2SeqLM.from_pretrained(avg_config.base_model_name_or_path)
        model_avg_tminus2 = PeftModel.from_pretrained(model_avg_tminus2, avg_tminus2_path, config=avg_config)
        model_avg_tminus2.print_trainable_parameters()
    else:
        # 1) Load time-(t-1) model
        model_tminus1 = AutoModelForSeq2SeqLM.from_pretrained(model_tminus1_path).to(device)
        model_tminus1.eval()

        # 2) Load t5_small_avg{t-2}
        model_avg_tminus2 = AutoModelForSeq2SeqLM.from_pretrained(avg_tminus2_path).to(device)
        model_avg_tminus2.eval()

    state_tminus1 = model_tminus1.state_dict()
    state_avg_tminus2 = model_avg_tminus2.state_dict()
    
    for name in state_tminus1:
        if name in state_avg_tminus2 and state_avg_tminus2[name].shape == state_tminus1[name].shape:
            state_tminus1[name] =  state_tminus1[name] 
            # + alpha * (state_tminus1[name] - state_avg_tminus2[name])
# * state_tminus1[name] + (1.0 - alpha)
    model_tminus1.load_state_dict(state_tminus1)
    return model_tminus1


def group_texts(examples, block_size):
    # Concatenate all texts.
    concatenated_examples = {k: list(chain(*examples[k])) for k in examples.keys()}
    total_length = len(concatenated_examples[list(examples.keys())[0]])
    # We drop the small remainder, we could add padding if the model supported it instead of this drop, you can
    # customize this part to your needs.
    if total_length >= block_size:
        total_length = (total_length // block_size) * block_size
        # Split by chunks of max_len.
    result = {
            k: [t[i : i + block_size] for i in range(0, total_length, block_size)]
            for k, t in concatenated_examples.items()
    }
    result["labels"] = result["input_ids"].copy()
    return result
    
def lm_preprocess_function(examples):
    premises = [ex for ex in examples[data_args.input_column_1]]
    # if data_args.input_column_1 and data_args.input_column_2 != "None":
        # hypotheses = [ex for ex in examples[data_args.input_column_2]]
        # inputs = [f"{data_args.source_prefix_1} " + x + f" {data_args.source_prefix_2} " + y for x,y in zip(premises, hypotheses)]
    # else:
    inputs = [data_args.source_prefix_1 + x for x in premises]
    model_inputs = tokenizer(inputs)
    model_inputs = group_texts(model_inputs, data_args.max_source_length)
    source = {key: model_inputs[key][:-1] for key in model_inputs.keys()}
    targets = {key: model_inputs[key][1:] for key in model_inputs.keys()}
    result = {'input_ids': source['input_ids'], 'attention_mask': source['attention_mask'], 'labels': targets['input_ids']}
    return result


def main():
    parser = argparse.ArgumentParser(description="Run evaluation with a specific seed.")
    parser.add_argument("--seed", type=int, default=67, help="Random seed for reproducibility.")
    args = parser.parse_args()

    seed = args.seed
    
    news_sum_eval_dir = "./datasets/newsroom/summarization/test/"
    
    start_date = datetime(2012, 1, 1)
    end_date = datetime(2017, 1, 1)
    
    date_list = []
    current = start_date
    while current <= end_date:
        if not (
            (current.year == 2012 and current.month == 8) 
            or (current.year == 2016 and current.month == 6)
        ):
            date_list.append((current.year, current.month - 1))
        current += relativedelta(months=1)
    model_name = "t5-large"
    setting = "current_model_wmt"
    model_directory = f"./models_month_wmtlm_{model_name}_seed_{seed}"
    avg_model_directory = f"./models_month_wmtlm_continual_{model_name}_seed_{seed}"

    T = len(date_list)

    global data_args
    data_args = DataArgs()
    training_args = get_training_args()
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    global tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, revision="main")

    eval_datasets = [None] * T
    time_steps = []
    for i, (eval_year, eval_month) in enumerate(date_list):
        ts_str = f"wmt_lm_{eval_year}_{eval_month:02d}"
        time_steps.append(ts_str)
        val_file  = f"{eval_year}_{eval_month}_test"

        print(f"Loading eval file: {val_file}")
        raw_datasets = {}
        raw_datasets["validation"] = load_dataset(
                data_args.dataset_name,
                # data_args.dataset_config_name,
                split=val_file,
                )

        if "validation" not in raw_datasets:
            raise ValueError("--do_eval requires a validation dataset")
        
        eval_dataset = raw_datasets["validation"]
        print(f"Loaded {len(eval_dataset)} examples from {val_file}")
        if data_args.max_eval_samples is not None:
            max_eval_samples = min(len(eval_dataset), data_args.max_eval_samples)
            eval_dataset = eval_dataset.select(range(max_eval_samples))
        
        column_names = eval_dataset.column_names
        with training_args.main_process_first(desc=f"validation dataset map pre-processing {ts_str}"):
            eval_dataset = eval_dataset.map(
                lm_preprocess_function,
                batched=True,
                num_proc=data_args.preprocessing_num_workers,
                remove_columns=column_names,
                load_from_cache_file=not data_args.overwrite_cache,
                desc=f"Running tokenizer on validation dataset for {ts_str}",
            )

        eval_datasets[i] = eval_dataset

    alpha_candidates = [
        -0.00245135, -0.0040182, -0.00800172, -0.03028764, 
        -0.0578026,  -0.08428794, -0.12675026, 
        -0.15545513, -0.31088753,
        -0.42982656, -0.50342414, -0.60430035, -0.68195227,
        -0.7452726,  -0.81508674, -0.914321, -1.,
        0.00245135, 0.0040182, 0.00800172, 0.03028764, 
        0.0578026,  0.08428794, 0.12675026, 
        0.15545513, 0.31088753,
        0.42982656, 0.50342414, 0.60430035, 0.68195227,
        0.7452726,  0.81508674, 0.914321, 1.0
    ]
    # alpha_candidates = [ 0.60430035, 0.68195227, 0.7452726,  0.81508674,0.912323, 0.923467, 
                        # 0.936782, 0.947821, 0.956892, 0.968923, 0.978291, 0.988181, 0.991929, 0.993849, 0.995939, 1.0]

    model_dirs     = [f"{model_directory}/{ts}" for ts in time_steps]
    avg_model_dirs = [f"{avg_model_directory}/{ts}" for ts in time_steps]

   
    total_count_time = 13
    for time_idx in range(total_count_time):
      alpha_candidates = [1.0]
      alpha_cumulative_losses = {alpha: 0.0 for alpha in alpha_candidates}
      best_for_t = {}
      for t in range(3, T-(time_idx + 1)):
        eval_dataset_t = eval_datasets[t + time_idx]
        if eval_dataset_t is None:
            print(f"[WARN] No eval dataset for t={t + time_idx} ({time_steps[t +  time_idx]}). Skipping.")
            continue
        
        if setting == "current_model":
            model_tminus1_path = model_dirs[t]
        else:
            model_tminus1_path = model_dirs[t+time_idx]
            
        avg_tminus2_path   = model_dirs[t-2]

        print(f"\n===== Time step t={t + time_idx}:  model_{t-1} + avg_{t-2} -> evaluate on t={t + time_idx} dataset =====")
        print(f"  model_{t-1} path = {model_tminus1_path}")
        print(f"  avg_{t-2} path   = {avg_tminus2_path}")
        print(f"  eval dataset for t={t + time_idx} => {time_steps[t + time_idx]}.jsonl")

        best_alpha = None
        best_loss = float("inf")
        best_rouge = None
        best_metrics = {}
        alpha_loss_data = []
        for alpha in alpha_candidates:
            print(f"  Trying alpha={alpha}")
            model = build_predicted_model(
                model_tminus1_path=model_tminus1_path,
                avg_tminus2_path=avg_tminus2_path,
                alpha=alpha,
                device=device,
                lora=data_args.lora
            )
            
            if model.config.decoder_start_token_id is None and isinstance(tokenizer, (MBartTokenizer, MBartTokenizerFast)):
                if isinstance(tokenizer, MBartTokenizer):
                    model.config.decoder_start_token_id = tokenizer.lang_code_to_id[data_args.lang]
                else:
                    model.config.decoder_start_token_id = tokenizer.convert_tokens_to_ids(data_args.lang)

            if model.config.decoder_start_token_id is None:
                raise ValueError("Make sure that `config.decoder_start_token_id` is correctly defined")

            metrics = evaluate_with_trainer(
                model=model,
                tokenizer=tokenizer,
                eval_dataset=eval_dataset_t,
                data_args=data_args,
                training_args=training_args,
                metric_key_prefix=f"eval"
            )
            loss = metrics.get("eval_loss", 0.0)
            print(f"    => alpha={alpha}, eval_loss={loss:.2f}")
            #   # Save alpha and loss
            alpha_cumulative_losses[alpha] = metrics.get("eval_loss", 0.0)

        print(alpha_cumulative_losses)
        for alpha, cumulative_loss in alpha_cumulative_losses.items():
            alpha_loss_data.append((alpha, cumulative_loss))
            if cumulative_loss < best_loss:
                best_loss = cumulative_loss
                best_alpha = alpha
                best_metrics = metrics

        best_for_t[t + time_idx] = {
            "best_alpha": best_alpha,
            "best_loss": best_loss,
            "metrics": best_metrics,
        }
        print(f"[Time t={t}] best alpha={best_alpha}, best loss={best_loss:.2f}\n")
        timestamp_csv = os.path.join(results_dir, f"{time_steps[t]}.csv")
        with open(timestamp_csv, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Alpha", "Loss"])
            writer.writerows(alpha_loss_data)

        print(f"Alpha-loss data saved to {timestamp_csv}")

      all_metric_keys = set()
      for t in best_for_t:
        all_metric_keys.update(best_for_t[t]["metrics"].keys())

      all_metric_keys = sorted(list(all_metric_keys))

      print("====== FINAL SUMMARY ======")
      for t in sorted(best_for_t.keys()):
        info = best_for_t[t]
        print(f" Time t={t} ({time_steps[t]}): alpha={info['best_alpha']}, loss={info['best_loss']:.2f}")
      print("===========================")

      csv_path = f"{setting}_loss_{model_name}_idx_{time_idx}_{seed}.csv"
      print(f"\nSaving best alphas to {csv_path} ...")

      with open(csv_path, mode="w", newline="") as f:
        writer = csv.writer(f)

   
        header = ["Time_Index", "Time_Step", "Alpha"] + all_metric_keys
        writer.writerow(header)

        for t in sorted(best_for_t.keys()):
            info = best_for_t[t]
            metrics_values = [info["metrics"].get(k, "N/A") for k in all_metric_keys]  # Handle missing keys

            writer.writerow([t, time_steps[t], info["best_alpha"]] + metrics_values)

      print(f"Done. All metrics saved to {csv_path}.")

if __name__ == "__main__":
    main()
