# Changes for train_search
darts_train_search.py has been refactored into a modular function darts_arch_search(dataset_name) and now:

* Trains with DARTS for a fixed number of epochs.

* Tracks the best genotype based on validation accuracy.

* Saves that genotype to a JSON file.

* Returns it as a Python dictionary for downstream HPO or training.

Removed analyze_dataset(dataset_name), unnecessary now, since automl_pipeline.py already does that and saves the metadata as a JSON. 

Made all paths OS-independent using os.path.join(...) 

Removed fallback logic for metadata (which assumed wrong working directories)

✅ run_darts_search() returning both best_val_acc and best_genotype

✅ darts_arch_search() at the bottom, responsible for:

* printing the best validation accuracy

* printing and logging the best genotype

* saving the genotype to JSON

* returning genotype_dict

# Changes for full train
We createted a function: full_train(dataset_name, best_architecture_params, best_hpo_params)

It will:
* Load the correct genotype from best_architecture_params

* Apply all hyperparameters from best_hpo_params

* Use early stopping

* Match the behavior and output format of final_train() from Optuna

* Log final validation accuracy and optionally test set performance

## Changes Made
* Converted the main() block into full_train(...)

* Replaced args = SimpleNamespace(...) with args passed from the pipeline

* Removed hardcoded paths and dependencies on global args

* Used dataset_name to dynamically build paths and datasets

* Ensured the print/log behavior mirrors final_train() in optuna_train.py
# Test the training 

evaluate_on_test(dataset_name, best_architecture_params, save_dir)
* Loads final trained model from save_dir/weights.pt

* Uses test.csv and images_test/ for evaluation

* Applies correct transform (from dataset_analysis_<name>.json)

* Logs:
> * Accuracy
> * Full classification report
> * To log.txt inside save_dir

# Optuna-based DARTS HPO script
Key Features:
* Accepts dataset_name and best_architecture_params

* Internally splits train.csv for validation

* Optimizes: learning_rate, weight_decay, batch_size, drop_path_prob

* Returns best_hpo_params for final training