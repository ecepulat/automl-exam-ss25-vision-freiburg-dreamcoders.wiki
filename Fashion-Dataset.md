|Dataset Name| # of Classes| # Train Samples | # Test Samples| # Channels | Resolution | Reference Accuracy|
| --- | --- | --- | --- | --- | --- | --- |
| Fashion | 10 | 60,000 | 10,000 | 1 | 28x28 | 0.88 |
| Flowers | 102 | 5732 | 2457 | 3 | 512x512 | 0.55 |
| Emotions | 7 | 28,709 | 7178 | 1 | 48x48 | 0.40 |
| Final Test Dataset | TBA | TBA | TBA | TBA | TBA | TBA | TBA|

# Choice of architecture(s)
Type Simple classification, large dataset

Chosen:
* Search Space: Cell-based
* Search Strategy: DARTS or Random Search with Weight Sharing

Why did we choose this search space and not others?

Here we have low resolution images (28x28), and we don’t need a large model. Also, since this is not a hard task we can define the search space by Cell-based because using  Hierarchical space would be too expressive for such a small input and this is overkilling and just wasting resources.

Why did we choose this search strategy and not others?

As we mentioned in our search space choice, the Fashion-MNIST dataset is low-resolution and relatively easy to learn. Therefore, we adopted a one-shot model approach, which builds a single over-parameterized supernetwork and efficiently explores architectures. Among these, we chose DARTS for its ability to perform gradient-based architecture search through continuous relaxation, making it faster and more efficient than discrete methods like ENAS or Random Search, which train one architecture at a time.

Although DARTS requires storing the full supernetwork in memory, this is manageable due to the small size of the architectures required for this dataset. We did not use Bayesian Optimization (e.g., TPE/SMAC) as it involves modeling the architecture-performance relationship, which adds unnecessary overhead for a simple task. While DARTS has known issues such as sensitivity to poorly optimized architectural weights (α), we initially experimented with vanilla DARTS due to its simplicity. If instability or ineffective architectures emerged (e.g., overuse of skip connections), we were prepared to switch to RobustDARTS, which stabilizes the search by stopping early based on validation loss curvature. We considered SmoothDARTS as well, but opted against it due to its added complexity and hyperparameters, which were not needed for this task.

How does DARTS work?

Imagine we have an image, but we don't know which operations (e.g., 3×3 conv, 5×5 conv, max pooling, etc.) to apply. DARTS handles this by using all of these operations in the search space and assigning each one a weight α (initialized randomly at first). It applies all operations separately to the image and then combines the results by weighting them with α. This gives us a feature map.The process continues layer by layer: at each step, all candidate operations are applied, and their outputs are combined based on their weights. Eventually, we get a final output and compute the loss.During backpropagation, both the architecture weights α and the model weights w are updated using gradients. After training, we look at the learned α values and select the operation with the highest weight on each edge. This gives us the final, discrete architecture.

## Questions
Question 1:

What is the main difference between DARTS and the other one-shot NAS methods we saw before?

Answer:

DARTS uses continuous weights (α) to decide on the operations we should use. In other one-shot methods, on the other hand, such as standard weight-sharing NAS, we can use Random Search, which just selects one architecture, trains it for a couple of epochs, and returns the top-performing architecture for full training. Or we can use ENAS, which employs an RNN to select the architecture. After training the selected architecture for a few epochs, it uses the validation loss to give either a reward or punishment to the RNN. In both ENAS and Random Search, only the selected architecture’s weights are updated at the end of the batch or epoch. However, in DARTS, we update everything at the same time — both α and w.


Question 2:

How does DARTS optimize the architectural weights and one-shot weights?

Answer:

DARTS optimizes the architectural weights (α) and the one-shot model weights (w) using a bi-level optimization approach. In this setup, the model first updates the weights w by minimizing the training loss while keeping α fixed. Then, using the updated w, it updates the architecture parameters α by minimizing the validation loss. This process is repeated iteratively: for a given α, the model is trained to find the best w on the training set, and then α is updated to improve performance on the validation set. Through this alternating process, DARTS learns both the optimal network structure and its parameters in a way that encourages generalization.

Question 3:

What are DARTS’ main issues and how can they be fixed?

Answer:

DARTS is too sensitive to the architectural weights α. Finding the best α values for every new task is computationally expensive, and when they are poorly chosen, DARTS may return unreasonable or ineffective architectures (for example, ones that mostly use skip connections and don’t learn meaningful features). Two solutions are provided in the slides. RobustDARTS monitors the curvature of the validation loss, which refers to how sharply the loss changes with respect to α. If the curvature becomes too large, it suggests that the architecture is overfitting or entering an unstable region, so RobustDARTS stops the search early to prevent this. SmoothDARTS, on the other hand, applies random perturbations to the architecture weights α during training and also uses adversarial training on α, which means it adds small worst-case changes to α (in the direction that increases the validation loss the most) to make the architecture search more robust and avoid getting stuck in overly sharp or sensitive regions of the search space.

Question 4:

RobustDARTS stops the architecture optimization early, before the curvature of the validation loss becomes high. Why do you think this works?
[Hint: think about the discretization step after the DARTS search.]

Answer:

RobustDARTS stops the architecture optimization early to avoid entering regions of the search space where the validation loss becomes highly sensitive to small changes in the architecture parameters (α). When the curvature of the validation loss is high, it means the model is overfitting to the continuous α values, and small changes in α can cause large swings in performance. However, after the DARTS search, we discretize the architecture by selecting the strongest operation per edge (i.e., converting soft α values into hard decisions). If the α values have overfitted to a sharp region of the loss landscape, the final discretized architecture may perform poorly because it no longer benefits from the soft combination of operations. By stopping early—before the curvature becomes too high—RobustDARTS helps preserve architectures that generalize better after discretization.

# Space of Possible Augmentations 
Augmentation refers to techniques that artificially increase data variety during training, helping models generalize better. Common augmentations for image data include:

* Flipping (horizontal, vertical)

* Rotation

* Cropping

* Color jitter

* Scaling/stretching

* Noise injection

In this case, dataset is grayscale (1 channel), 28×28 pixels, applying heavy augmentations would distort the data and harm the inofrmation. So, for this dataset augmentation will not be used for both the search phase and final training.

# Choice and Design of Fidelity Dimension(s)

Fidelity Dimensions are variables like number of epochs, resolution, dataset fraction, or model size that you reduce during the search phase to save compute.

* Epochs: The number of passes through the full training data (e.g., 5, 10, 50, 100) Evaluates configurations faster when trained for fewer epochs; enables early rejection of bad candidates.

* Dataset Fraction: The percentage of the training dataset used (e.g., 20%, 50%, 100%) Reduces training time in the search phase by using a smaller sample of the full dataset.

* Resolution: Input image size (e.g., 28×28, 64×64, 128×128) Lower resolution speeds up training, but may lose fine details

* Model Size: Refers to the network width, number of filters, or channels in the architecture. Smaller models train faster and use less memory; can act as a low-fidelity proxy for final architecture


Fidelity is mainly about training budget. Below is a small table for possible fidelities for this set:

| Fidelity Type | Value During Search Phase | Final Training | Comments | 
| --- | --- | --- | --- |
| Epochs | 5-10** | 50-100 | Saves compute time, fast proxy of performance |
| Dataset Fraction | 20-50% of the training set | 100% | Cheap early evaluations during search |  
| Resolution | 28x28 | 28x28| Will not be changed, there will be no gain from downscaling| 
| Model Size| Small CNN or ResNet18 | Small CNN or ResNet18 | Larger models won’t give much gain |

** We can also try 3–5 epochs during search to test more candidates quickly, and increase if needed.

Resolution and Augmentation as fidelity will not be used since there will be no gain from downscaling and distorting images, it’s best to keep them fixed.

## For the DARTS code that we found:

python train_search.py # low fidelity

<br /> --epochs default=10

<br />--train_portion default=0.5 

<br />--init_channels default=8

python train.py 

  --epochs default=100

  --train_portion  default=1.0

  --init_channels  default=36
