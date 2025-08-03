<img width="600" height="480" alt="Screenshot from 2025-07-29 14-24-17" src="https://github.com/user-attachments/assets/dfba8a35-dade-4823-95a3-a091c6f40939" />



Okay great. But it is not that simple. When we have too big images = high resolution for example 512x512 it is still hard for BO to search in the space. So we still need multi-fidelity techniques specially on the image resolution. So what do we do? We reduce the img reso when we do the arch search. Ok good but how much should we reduce?   Answer: **We should reduce the reso enough to speed up the search, but keep it large enough to find an architecture that will also perform well on original size of the images.**  So should we do it half maybe? Like if you have 512x512 then use 256x256 during search. 

Another thing, we know that EfficientNet-B4 worked really well on this flower dataset (512x512):
Epoch 6: Loss=0.0266, Accuracy=0.9931
🧪 Validation Accuracy after Epoch 6: 0.9837

⏱️ Total Training Time: 1839.69 seconds

✅ Test Accuracy: 0.9837

How should we shape our search space (optuna_train_search.py) and possible architecture (model_builder.py) by using this prior knowledge?

<img width="674" height="568" alt="image" src="https://github.com/user-attachments/assets/927ffa75-5161-45df-8bd9-f2455bfdec5d" />









Downsampling logic!! If you downsample too much the resolution shrinks. So you will define a downsampling budget according to the resolution of the input image:


<img width="400" height="350" alt="image" src="https://github.com/user-attachments/assets/eddf138a-0025-4112-aa9f-87c832338056" />




The importance of Defining the HPO Space with Prior Knowledge

During hyperparameter optimization, we defined a broad search space that included multiple optimizer types (Adam, SGD, RMSprop, AdamW), a wide learning rate range, and varying values for min_samples_per_class and batch_size. Despite this, Optuna selected a configuration using the RMSprop optimizer with a very low learning rate of approximately 1.84e-5 as the best trial based on validation accuracy. However, when this configuration was evaluated on the test set, it performed worse than a manually chosen baseline configuration that used the Adam optimizer with a standard learning rate of 1e-4. This discrepancy suggests that RMSprop may not be well-suited for our convolutional architecture and high-resolution image classification task. It also highlights the importance of constraining the search space based on domain knowledge—in this case, favoring optimizers like Adam and AdamW which are empirically more effective for deep vision models.

Suggestions in case of  " hyperparameter optimization (HPO) selects a configuration that performs worse than the baseline." 
1. Fix the Optimizer Search Space:
RMSprop is outdated for CV and often unstable for deep CNNs. 
SGD requires heavy tuning (e.g., momentum, learning rate schedule) and longer training to shine.

optimizer_name = trial.suggest_categorical("optimizer", ["Adam", "AdamW"])

2. Tune Weight Decay (L2 Regularization)
 Regularization is crucial to control overfitting, especially on small or imbalanced datasets like Flowers.

weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)

if optimizer_name == "Adam":
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
elif optimizer_name == "AdamW":
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

3. Warm-Start Optuna with Your Best Known Config
So we realized a set of hyperparameters works well so use this as a baseline. Optuna will try to outperform that.

study.enqueue_trial({
    "min_samples_per_class": 200,
    "batch_size": 32,
    "optimizer": "Adam",
    "learning_rate": 1e-4,
    "weight_decay": 1e-4
})

4. Increase Epochs if Budget Allows
Try different HP settings for longer. 

Problem: When we run EfficientNET-B4 on the flowers dataset it showed good convergence but when we found our custom architecture using NAS it's performance was highly below than EfficientNet. What can we do (not dataset specific)?  What are the reasons?


<img width="300" height="200" alt="EfficientNet-B4_convergence" src="https://github.com/user-attachments/assets/14b17b79-373c-4477-812a-07c2e91a4486" />

<img width="300" height="200" alt="custom_flowers_convergence" src="https://github.com/user-attachments/assets/dbd682f2-42ad-4cba-88d0-109df31df9cd" />
The thing is we have a limited time in NAS, so we cannot just give a huge space and hours to run and expect optuna to find the best architecture. But rather we should give a reasonable space. 

 Things we can do in NAS:
1-Require at least one pooling layer (avg or max) Prevent degenerate architectures with "pool_type": "none".(remove none)
2- Vary number of layers per trial: e.g., 9–15	Improves exploration of depth vs performance (it was 6-12)
3- Remove expansion 1 from the search space. EfficientNet always uses expansion ≥ 3 (most often 6).
expansion = 6 if i < 3 else trial.suggest_categorical(f"expansion{i}", [3, 4, 6]) -> This ensures strong early layers (first 3 blocks) and saves bad trials from under-expressiveness.
4- use_residual = True if i >= num_layers // 2 else trial.suggest_categorical(f"useresidual{i}", [True, False])
Residuals help deeper blocks converge faster.
5- use_depthwise = trial.suggest_categorical(f"usedepthwise{i}", [True, False]) if i % 2 == 0 else False
This limits depthwise to ~50% of blocks in a deterministic but flexible way.
6- Encouraging Hierarchical Filter Growth. Dont chose randomly. Random filters like 160 → 64 → 192 break feature hierarchy and confuse the learning process. This wastes time. 
<img width="500" height="300" alt="Pasted image" src="https://github.com/user-attachments/assets/eff8b8c5-c4b8-411f-a682-c40eb334a0ee" />

Things we can do in HPO:
1- learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True)  
Adam	Mixes weight decay into gradient updates (bad)	More sensitive to large LRs
AdamW	Applies weight decay outside of gradients (decoupled) ✅	More stable with higher LRs ✅
🚫 With Adam:
    Weight decay interferes with gradient momentum
    Too high learning rate → explodes easily
    Typically needs smaller LR (1e-4 to 5e-4)
✅ With AdamW:
    Weight decay applied after the gradient step
    Learns faster and more stable under higher LR
    Works well with larger LR (3e-4 to 3e-3)

**Problem_ Custom starts with a really high loss. ** -> this can be due to wrong weight initialization. 
In the final training 
Layer	Default in PyTorch	Best for ReLU
Conv2d	kaiming_uniform_	kaiming_normal_ ✅
Linear	kaiming_uniform_	kaiming_normal_ ✅

✅ Recommendation Summary
1. Keep using ReLU
    It's efficient, widely supported, and fits your NAS search space.
    Works perfectly with kaiming_normal_ initialization.
    No need to increase complexity unless you're trying high-depth models or transformers.
2. Manually apply kaiming_normal_ initialization
    Because PyTorch uses kaiming_uniform_ by default, which is slightly worse in convergence for deep ReLU networks.
    kaiming_normal_ typically gives lower starting loss and faster convergence, especially in CNNs.

Higher initial loss	Lower initial loss ✅
Slower convergence	Faster convergence ✅
Potential instability	More stable gradients ✅
Depends on PyTorch default	You're in full control ✅