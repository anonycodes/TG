<div align="center">

# Temporal Generalization: A Reality Check
</div>

TL;DR: The key to temporal generalization is not to design new algorithms, but to identify the reasonable assumptions about how the data generating process evolves over time.


## Abstract
Machine learning (ML) models often struggle to maintain performance under distribution shifts, leading to inaccurate predictions on unseen future data. In this work, we investigate whether and under what conditions models can achieve such a generalization when relying solely on past data. We explore two primary approaches: convex combinations of past model parameters (parameter interpolation) and explicit extrapolation beyond the convex hull of past parameters (parameter extrapolation). We benchmark several methods within these categories on a diverse set of temporal tasks, including language modeling, news summarization, news tag prediction, academic paper categorization, satellite image-based land use classification over time, and historical yearbook photo gender prediction. Our empirical findings demonstrate that none of the evaluated methods consistently outperforms the simple baseline of using the latest available model parameters in all scenarios. In the absence of access to future data or robust assumptions about the underlying data-generating process, these results underscore the inherent difficulties of generalizing to future data and warrant caution when evaluating claims of such generalization.

## 🚀 Getting Started

### Prerequisites

To set up the environment and install the necessary dependencies, run the following command:

```bash
pip install -r requirements.txt
```

## 📚 Datasets Overview and Instructions

This project utilizes several datasets to evaluate temporal generalization. Each dataset is organized within its specific folder. Below is an overview and instructions for setting them up.

### 1. NewsRoom

The NewsRoom dataset is used for tasks like news summarization and language modeling.

* **Download:** Obtain the dataset from the [official Newsroom website](https://lil.nlp.cornell.edu/newsroom/index.html).
* **Processing:** After downloading, process the dataset using the script provided in the ["Time Waits for No One!" repository](https://github.com/Temporal-Misalignment/time-waits-for-no-one) using the `newsroom_to_tempdrift.py` script.

### 2. Wilds-Time

The Wilds-Time collection includes several time-series datasets such as Yearbook, FMoW (Functional Map of the World), and ArXiv-Temporal.

* **Installation:** Install the `wildtime` package directly using pip:
    ```bash
    pip install wildtime==1.1.3
    ```
* **Dataset Access:** The datasets within Wilds-Time can typically be downloaded and prepared using scripts provided within the `wildtime` package.

## ⚙️ Model Training and Evaluation

Instructions for training and evaluating models on the different datasets are provided below.

### 1. NewsRoom

These instructions cover training for tasks like summarization and language modeling using the NewsRoom dataset.

* **Training:**
    Navigate to the `time_vectors` directory and run the fine-tuning script:
    ```bash
    bash fine_tune_month_models.sh
    ```
    This script will train models based on monthly data splits.

* **Parameter Aggregation/Evaluation:**
    After training, use the following script to process the parameters (e.g., for interpolation or extrapolation methods) and evaluate:

    * For **summarization** tasks:
        ```bash
        python get_monthly_summ_parameters.py
        ```
    * For **language modeling** tasks (assuming WMT setup):
        Replace `summ_` with `wmt_` in the script name or its arguments, for example:
        ```bash
        python get_monthly_wmt_parameters.py
        ```

### 2. Wilds-Time Datasets

For datasets within the Wilds-Time benchmark (e.g., Yearbook, FMoW, ArXiv), use the dataset-specific scripts for training and evaluation.

* **Example (Yearbook Dataset):**
    To train and evaluate a model on the Yearbook dataset, execute the corresponding script located in the `eval-stream` directory:
    ```bash
    bash eval-stream/yearbook.sh
    ```
    Refer to similar scripts in the `eval-stream` directory for other Wilds-Time datasets, adapting the script name as needed (e.g., `fmow.sh`, `arxiv.sh`).