We justified the resolution-based division of the pipeline into two distinct architecture search, HPO, and training strategies based on the resource-efficiency trade-offs and suitability of methods to different image complexities.

# Why Use Resolution to Split the Pipeline?
Motivation: The three development datasets—Fashion, Emotions, and Flowers—differ significantly in image resolution:
|Dataset | Resolution | Channels | Type|
|-- | -- | -- | -- |
|Fashion | 28×28 | 1 | Grayscale, low-res|
|Emotions | 48×48 | 1 | Grayscale, mid-res|
|Flowers | 512×512 | 3 | RGB, high-res|

Given this range, using a one-size-fits-all AutoML strategy would either underfit complex datasets or overkill simple ones. So, we made the resolution a branching criterion in our pipeline.


