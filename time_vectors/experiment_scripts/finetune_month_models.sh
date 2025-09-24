#!/bin/bash
#SBATCH --job-name=ft
#SBATCH --cpus-per-task=20
#SBATCH --time=3-00:00:00
#SBATCH --mem=100G
#SBATCH --partition=a100_short,radiology
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=a100-4018
#SBATCH --output=logs/avg_jobid_%j.out
#SBATCH --error=logs/avg_jobid_%j.err
#SBATCH --array=27,35,42,52,67

news_sum_train_dir="../datasets/newsroom/summarization/train/indivs/"

TASK_IDS=(27 35 42 52 67)
for i in "${!TASK_IDS[@]}"; do
    if [[ "${TASK_IDS[$i]}" == "$SLURM_ARRAY_TASK_ID" ]]; then
        SEED="${TASK_IDS[$i]}"
        break
    fi
done

LR=0.0008
MODEL="t5-small"
OUT_DIR="./models_month_${MODEL}_seed_${SEED}/"

if [[ $MODEL == "t5-3b" ]]; then
    LR=0.0002
    LORA_PHRASE="--lora"
elif [[ $MODEL == "t5-large" ]]; then
    LR=0.0008
    LORA_PHRASE="--lora"
else
    LR=0.0008
    LORA_PHRASE=""
fi

# Finetune NewsSum month models
if [[ -n "$news_sum_train_dir" ]]; then
    for train_year in {2012..2016}; do
        for train_month in {01..12}; do
            train_file="${news_sum_train_dir}${train_year}_${train_month}.jsonl"
            echo "Training on newsroom summarization ${train_year}_${train_month} with ${train_file}!"
            # Determine previous month and year
            train_month_int=$((10#$train_month))
            if [[ $train_month_int -eq 01 ]]; then
                prev_month=12
                prev_year=$((train_year - 1))
            else
                prev_month=$((train_month_int - 1))
                prev_year=$train_year
            fi

            prev_month=$(printf "%02d" $prev_month)

            if [[ $train_year -eq 2012 && $train_month_int -eq 01 ]]; then
                model_name=$MODEL
            else
                # model_name="./models_month_${MODEL}_seed_${SEED}/news_sum_${prev_year}_${prev_month}"
                model_name="./t5-small_model_last_month_t5small_final_vecs_test_${SEED}/t5-small_news_sum_${prev_year}_${prev_month}"
            fi
            
            echo "Using model: $model_name with learning rate: $LR"
            echo $LORA_PHRASE

            if [[ -f "$train_file" ]]; then
                python -u ../finetuning_scripts/finetune_t5_summarization.py \
                    --model_name_or_path $MODEL \
                    --do_train \
                    --train_file $train_file \
                    --text_column "text" \
                    --summary_column "summary" \
                    --output_dir "${OUT_DIR}news_sum_${train_year}_${train_month}" \
                    --seed $SEED \
                    --save_steps 200 \
                    --save_strategy no \
                    --learning_rate $LR \
                    --source_prefix 'summarize: ' \
                    --gradient_accumulation_steps 8 \
                    --ddp_find_unused_parameters False \
                    --per_device_train_batch_size 2 \
                    --per_device_eval_batch_size 2 \
                    --predict_with_generate \
                    # --overwrite_output_dir true \
                    $LORA_PHRASE \
            else
                echo "Skipping ${train_year}_${train_month} as no file was found."
            fi
        done
    done
fi

dataset_name="KaiNylund/WMT-month-splits"
if [[ -n "$news_sum_train_dir" ]]; then
    for train_year in {2012..2016}; do
        for train_month in {0..11}; do
            
            # Skip missing months
            train_month_int=$((10#$train_month))
            if ([[ $train_year -eq 2012 && $train_month_int -eq 7 ]]) ||
               ([[ $train_year -eq 2016 && $train_month_int -eq 5 ]]); then
                echo "Missing split for WMT LM ${train_year}_${train_month}!"
                continue
            fi
            
            train_file="${train_year}_$((10#$train_month))_train"
            echo "Training on WMT LM ${train_year}_${train_month}!"
            
            if [[ $train_month_int -eq 0 ]]; then
                prev_month=11 
                prev_year=$((train_year - 1))
            elif ([[ $train_year -eq 2012 && $train_month_int -eq 8 ]]) || 
                 ([[ $train_year -eq 2016 && $train_month_int -eq 6 ]]); then
                prev_month=$((train_month_int - 2))
                prev_year=$train_year
            else
                prev_month=$((train_month_int - 1))
                prev_year=$train_year
            fi
            
            prev_month=$(printf "%02d" $prev_month)
            
            if [[ $train_year -eq 2012 && $train_month_int -eq 0 ]]; then
                model_name=$MODEL
            else
                model_name="./models_month_wmtlm_${MODEL}_seed_${SEED}/wmt_lm_${prev_year}_${prev_month}"
            fi
            
            echo "Using model: $model_name with learning rate: $LR"
            echo $LORA_PHRASE
            
            python -u ../finetuning_scripts/finetune_t5.py  \
                --model_name_or_path $model_name \
                --dataset_name $dataset_name \
                --train_split $train_file \
                --do_train \
                --input_column_1 "text" \
                --output_dir "${OUT_DIR}wmt_lm_${train_year}_$(printf "%02d" $train_month_int)" \
                --seed $SEED \
                --save_steps 200 \
                --save_strategy no \
                --source_prefix_1 "lm:" \
                --target_label label \
                --learning_rate $LR \
                --max_predict_samples 1000 \
                --max_source_length 128 \
                --max_target_length 128 \
                --gradient_accumulation_steps 8 \
                --ddp_find_unused_parameters False \
                --per_device_train_batch_size 2 \
                --per_device_eval_batch_size 2 \
                --predict_with_generate \
                --patience 3 \
                --overwrite_output_dir \
                --lm
        done
    done
fi