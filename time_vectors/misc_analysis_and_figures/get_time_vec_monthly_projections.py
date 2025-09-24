import numpy as np
import umap
import os
import torch
from sklearn.decomposition import PCA
from transformers import AutoModelForSeq2SeqLM
from collections import defaultdict
import matplotlib.pyplot as plt

# ===== Global matplotlib settings for publication =====
plt.rcParams.update({
    "font.size": 16,
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "figure.titlesize": 18,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

# ===== Optional custom PCA reducers =====
class BottomPCAReducer:
    def __init__(self, n_components=2):
        self.n_components = n_components
        self.pca = None
        self.components_ = None

    def fit(self, X):
        self.pca = PCA()
        self.pca.fit(X)
        self.components_ = self.pca.components_[-self.n_components:]
        return self

    def transform(self, X):
        return np.dot(X, self.components_.T)

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)
import numpy as np
import random # Ensure this is at the top of your file
from sklearn.decomposition import PCA
import gc # For garbage collection, just in case

class RandomPCAReducer:
    def __init__(self, n_components=2, pool_size=100):
        if n_components > pool_size:
            # Adjust pool_size if it's too small for n_components, or raise error
            # For simplicity, let's ensure pool_size is adequate or cap n_components
            print(f"Warning: n_components ({n_components}) > pool_size ({pool_size}). Adjusting pool_size to {n_components}.")
            pool_size = n_components
            # Alternatively, one could raise an error:
            # raise ValueError(f"n_components ({n_components}) cannot be greater than pool_size ({pool_size}).")

        self.n_components = n_components
        self.pool_size = pool_size
        self._internal_pca = None
        self.components_ = None

    def fit(self, X):
        n_samples, n_features = X.shape
        print(f"RandomPCAReducer: Input X shape: {X.shape}, dtype: {X.dtype}, C_CONTIGUOUS: {X.flags['C_CONTIGUOUS']}")

        actual_pool_size = min(self.pool_size, n_samples, n_features)

        if self.n_components > actual_pool_size:
            print(f"Warning: Requested n_components ({self.n_components}) is > achievable pool size ({actual_pool_size}) "
                  f"due to limited samples/features. Will select all {actual_pool_size} components.")
            # This assignment was missing in the previous version, leading to potential issues later
            self.n_components = actual_pool_size
            if self.n_components == 0:
                raise ValueError("Cannot select 0 components. Check input data and pool_size.")
        
        # If actual_pool_size becomes 0 (e.g. X had 0 samples/features, though unlikely here)
        if actual_pool_size == 0:
            raise ValueError("actual_pool_size is 0. Cannot fit PCA.")


        print(f"RandomPCAReducer: Fitting internal PCA. Target pool_size: {actual_pool_size}, n_components to select: {self.n_components}")
        
        # Determine svd_solver
        # 'randomized' is good for n_components << n_features
        # It requires n_components < min(n_samples, n_features)
        svd_solver_to_use = 'auto' # Default
        if actual_pool_size < min(n_samples, n_features) * 0.9 and actual_pool_size < 500 : # Ensure it's significantly smaller
            svd_solver_to_use = 'randomized'
            print(f"RandomPCAReducer: Using svd_solver='{svd_solver_to_use}' with copy=False.")
        else:
            # If actual_pool_size is close to min(n_samples, n_features), 'full' might be chosen by 'auto'
            # or 'arpack' if n_components < min(X.shape)-1
            # For very wide matrices where even 'auto' might struggle if it doesn't pick 'randomized',
            # and if 'randomized' isn't suitable due to actual_pool_size, this is tricky.
            # 'full' with copy=False is the main hope if 'randomized' isn't picked.
            print(f"RandomPCAReducer: Using svd_solver='{svd_solver_to_use}' (likely 'full' or 'arpack' via 'auto') with copy=False.")

        # Key changes: copy=False
        self._internal_pca = PCA(n_components=actual_pool_size, copy=False, svd_solver=svd_solver_to_use)
        
        try:
            print("RandomPCAReducer: Attempting self._internal_pca.fit(X)...")
            self._internal_pca.fit(X)
            print("RandomPCAReducer: PCA fitting complete.")
        except MemoryError as me:
            print(f"RandomPCAReducer: MemoryError during PCA fit! {me}")
            gc.collect() # Try to free memory
            raise
        except Exception as e:
            print(f"RandomPCAReducer: Exception during PCA fit! Type: {type(e)}, Error: {e}")
            # If the chosen svd_solver failed, and it wasn't 'full', try 'full' as a last resort,
            # though 'full' is most likely to cause OOM if 'randomized' did.
            # This fallback might not be useful if OOM is the issue.
            if svd_solver_to_use != 'full':
                 print(f"RandomPCAReducer: svd_solver='{svd_solver_to_use}' failed. Retrying with svd_solver='full' and copy=False.")
                 self._internal_pca = PCA(n_components=actual_pool_size, copy=False, svd_solver='full')
                 try:
                     self._internal_pca.fit(X)
                     print("RandomPCAReducer: PCA fitting with svd_solver='full' complete.")
                 except Exception as e2:
                     print(f"RandomPCAReducer: PCA fitting with svd_solver='full' also failed: {e2}")
                     raise e2
            else:
                raise e


        pool_of_components = self._internal_pca.components_
        num_components_in_pool = pool_of_components.shape[0]

        # Adjust self.n_components again if PCA returned fewer components than actual_pool_size
        if num_components_in_pool < self.n_components:
            print(f"Warning: PCA returned only {num_components_in_pool} components from pool, "
                  f"which is less than the target n_components ({self.n_components}). "
                  f"Adjusting n_components to {num_components_in_pool}.")
            self.n_components = num_components_in_pool
            if self.n_components == 0:
                raise ValueError("PCA returned 0 components. Cannot proceed.")
        
        if self.n_components == 0 and num_components_in_pool > 0: # Should not happen if logic above is correct
            print("Warning: self.n_components became 0 but pool has components. Defaulting to 1.")
            self.n_components = 1 # Ensure we pick at least one if possible

        if num_components_in_pool == 0: # If pool is empty
             raise ValueError(f"PCA fitting resulted in an empty pool of components ({num_components_in_pool}). Cannot select random components.")


        print(f"RandomPCAReducer: Selecting {self.n_components} random indices from the pool of {num_components_in_pool} calculated components.")
        # Ensure self.n_components is not greater than num_components_in_pool for random.sample
        k_to_sample = min(self.n_components, num_components_in_pool)
        if k_to_sample == 0 and num_components_in_pool > 0: # If self.n_components became 0 but pool is not empty.
            k_to_sample = 1 # Sample at least one component.
        elif k_to_sample == 0 and num_components_in_pool == 0:
            raise ValueError("Cannot sample 0 components from an empty pool.")


        random_indices = random.sample(range(num_components_in_pool), k_to_sample)
        self.components_ = pool_of_components[random_indices, :]
        
        print(f"RandomPCAReducer: Selected components. Shape: {self.components_.shape}")
        # Explicitly delete large intermediate objects and collect garbage
        del pool_of_components
        if hasattr(self._internal_pca, 'singular_values_'): # Other large arrays PCA might hold
            del self._internal_pca.singular_values_
        # Potentially more attributes to delete if memory is extremely tight
        gc.collect()
        return self

    def transform(self, X):
        if self.components_ is None:
            raise RuntimeError("Reducer has not been fitted yet. Call fit() before transform().")
        return np.dot(X, self.components_.T)

    def fit_transform(self, X):
        self.fit(X)
        # X might have been modified in-place if copy=False was effective during fit's centering.
        # However, the transform step needs the original X (or rather, X projected onto the chosen components).
        # The PCA `transform` method correctly handles whether the PCA instance was fitted on centered data.
        # So, we directly use the transform method of the *fitted* PCA instance, but on the *original X*
        # projected onto *our randomly selected subset* of components.
        # The `self.components_` are already the transformed axes.
        return self.transform(X) # self.transform uses self.components_ which are the correct axes.
    
    
# ===== Utilities =====
def get_model_flattened_weights(model):
    model_sd = model.state_dict()
    weights = []
    with torch.no_grad():
        for param in model_sd.values():
            weights.append(param.detach().numpy().flatten())
    return np.hstack(weights)

# ===== Main projection + plotting logic =====
def project_vec_params(out_path, base_model_name, proj_model_paths, labels, params, reducer, num_layers=6):
    vec_proj_param_weights = defaultdict(list)
    valid_labels = []

    for model_path, label in zip(proj_model_paths, labels):
        if not os.path.exists(model_path):
            print(f"Skipping missing model: {model_path}")
            continue
        print(f"Loading {model_path}")
        proj_model = AutoModelForSeq2SeqLM.from_pretrained(model_path).eval()
        model_params = dict(proj_model.named_parameters())

        for param in params:
            if str(num_layers - 1) in param:
                averaged = []
                for i in range(num_layers):
                    layer_param = param.replace(str(num_layers - 1), str(i))
                    weights = model_params[layer_param].detach().numpy().flatten()
                    averaged.append(weights)
                weights = np.mean(averaged, axis=0)
            elif param == "all":
                weights = get_model_flattened_weights(proj_model)
            else:
                weights = model_params[param].detach().numpy().flatten()
            vec_proj_param_weights[param].append(weights)

        valid_labels.append(label)
        del proj_model

    # Perform PCA or other reduction
    vec_param_projections = {}
    for param, weight_vecs in vec_proj_param_weights.items():
        vec_weights = np.array(weight_vecs)
        print(f"Projecting {param} with shape {vec_weights.shape}")
        projections = reducer.fit_transform(vec_weights)
        vec_param_projections[param] = {
            'projections': projections,
            'labels': valid_labels
        }

    # Save projection
    np.save(out_path, vec_param_projections)
    print(f"✅ Saved projections to {out_path}")

    # ===== Plotting =====
    print("📊 Generating visualizations...")
    plot_dir = os.path.splitext(out_path)[0] + "_plots"
    os.makedirs(plot_dir, exist_ok=True)

    for param_name, param_data in vec_param_projections.items():
        projections = param_data["projections"]
        labels = param_data["labels"]

        unique_labels = sorted(set(labels))
        label_to_index = {lbl: i for i, lbl in enumerate(unique_labels)}
        label_indices = [label_to_index[lbl] for lbl in labels]

        # Limit colorbar ticks
        max_ticks = 15
        step = max(1, len(unique_labels) // max_ticks)
        displayed_labels = unique_labels[::step]

        plt.figure(figsize=(8, 6))
        scatter = plt.scatter(
            projections[:, 0],
            projections[:, 1],
            c=label_indices,
            cmap="viridis",
            s=80,
            edgecolor='k'
        )
        cbar = plt.colorbar(scatter, ticks=[label_to_index[lbl] for lbl in displayed_labels])
        cbar.ax.set_yticklabels(displayed_labels)
        cbar.set_label("Month", fontsize=16)
        cbar.ax.tick_params(labelsize=14)

        plt.title(f"{param_name}")
        plt.xlabel("PCA Component 1")
        plt.ylabel("PCA Component 2")
        plt.tight_layout()

        plot_path = os.path.join(plot_dir, f"{param_name.replace('.', '_')}.pdf")
        plt.savefig(plot_path)
        plt.close()
        print(f"✅ Saved plot: {plot_path}")

# ===== Model/parameter config =====
model_name_to_num_layers = {
    "t5-small": 6,
    "t5-large": 24,
    "t5-3b": 24
}

model_name_to_proj_params = {
    "t5-small": [
        'shared.weight',
        "encoder.final_layer_norm.weight",
        "decoder.final_layer_norm.weight",
        "encoder.block.5.layer.0.SelfAttention.v.weight",
        "decoder.block.5.layer.1.EncDecAttention.v.weight",
        "encoder.block.5.layer.1.DenseReluDense.wi.weight",
        "decoder.block.5.layer.2.DenseReluDense.wi.weight",
        "encoder.block.5.layer.1.DenseReluDense.wo.weight",
        "decoder.block.5.layer.2.DenseReluDense.wo.weight"
    ]
}

# ===== Main run block =====
if __name__ == "__main__":
    model_name = "t5-small"
    task = "wmt_lm"
    root_path = f"../experiment_scripts/models_month_wmtlm_continual_{model_name}_seed_27"

    proj_model_paths = []
    labels = []

    for year in range(2012, 2017):
        for month in range(0, 12):
            label = f"{year}-{month:02d}"
            model_path = os.path.join(root_path, f"{task}_{year}_{month:02d}")
            proj_model_paths.append(model_path)
            labels.append(label)

    num_layers = model_name_to_num_layers[model_name]
    param_names = model_name_to_proj_params[model_name]
    out_path = f"./projections_new/{model_name}_{task}_monthly_proj_pca_top_params.npy"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    print("🧠 Using PCA for dimensionality reduction")
    reducer = RandomPCAReducer(n_components=2)

    project_vec_params(
        out_path,
        model_name,
        proj_model_paths,
        labels,
        param_names,
        reducer,
        num_layers=num_layers
    )
