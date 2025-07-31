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
