Class imbalance can severely affect both training and evaluation in the AutoML pipeline — especially if the pipeline is meant to generalize across multiple datasets without manual tuning. 

|Component | Impact of Imbalance |
| -- | -- |
| Model Training | Biases the model toward frequent classes |
| Loss Function | Under-represents rare classes in gradient updates |
| Evaluation Metrics | Accuracy becomes misleading |
| Hyperparameter Optimization | HPO might favor hyperparams that perform well on majority class |

What to do for these components? 
* Automatic Class Distribution Analysis
* Adjust Loss Function
* * Use automatically weighted losses: CrossEntropyLoss(weight=class_weights)
* * Focal Loss (can be auto-enabled on imbalanced datasets)
* Augmentation Boosting for Minority Classes (optional)
* * Use oversampling + heavier augmentation on minority classes:
* * Use WeightedRandomSampler in PyTorch DataLoader or implement class-aware augmentation
* Evaluation: Use Class-Balanced Metrics
* * Instead of plain accuracy, compute:
> * * Macro F1-score
> * * Balanced Accuracy
> * * Confusion Matrix (auto-draw)
* HPO Objective Should Use Balanced Metrics
* * Ensure the optimization goal (e.g., Optuna objective) is not plain accuracy if imbalance is detected.