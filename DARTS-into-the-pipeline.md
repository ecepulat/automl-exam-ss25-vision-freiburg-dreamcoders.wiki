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

