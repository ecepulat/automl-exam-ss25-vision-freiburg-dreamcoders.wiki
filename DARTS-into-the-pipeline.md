darts_train_search.py has been refactored into a modular function darts_arch_search(dataset_name) and now:

* Trains with DARTS for a fixed number of epochs.

* Tracks the best genotype based on validation accuracy.

* Saves that genotype to a JSON file.

* Returns it as a Python dictionary for downstream HPO or training.
