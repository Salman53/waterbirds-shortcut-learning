# Shortcut Learning in CNNs on the Waterbirds Dataset

Saliency-based analysis of shortcut learning in ResNet-18, ResNet-50 and YOLO11m-cls, by Muhammad Salman Sabir (MSc Data Science, University of Catania).

**Main finding:** all three models lean on the background, but by very different amounts. ResNet-50 is the most robust (67.6% worst-group accuracy), while YOLO11m-cls collapses to 7.9% when a waterbird appears on land.

**Stack:** Python, PyTorch, Torchvision, Ultralytics YOLO, Grad-CAM

## Question

Waterbirds pairs two bird classes (landbird, waterbird) with two backgrounds (land, water). In training, class and background are strongly correlated, so a model can learn "water means waterbird" instead of recognising the bird. This project measures how much each model relies on that shortcut, rather than reporting only average accuracy.

## Data

| Slice | Type | Test images |
| --- | --- | --- |
| landbird_on_land | Bias-aligned | 2,255 |
| landbird_on_water | Conflict | 2,255 |
| waterbird_on_land | Conflict | 642 |
| waterbird_on_water | Bias-aligned | 642 |

Total test set: 5,794 images.

## Models and training

| Model | Initialisation | Epochs | Image size | Batch | Optimiser |
| --- | --- | --- | --- | --- | --- |
| ResNet-18 | ImageNet | 5 | 224 | 16 | Adam, lr 1e-4 |
| ResNet-50 | ImageNet | 5 | 224 | 16 | Adam, lr 1e-4 |
| YOLO11m-cls | Ultralytics pretrained | 5 | 224 | 8 | YOLO default |

All models had the same 5-epoch budget for a controlled comparison. ResNet checkpoints were picked on validation performance. YOLO11m-cls was used in classification mode, with the dataset reorganised into the Ultralytics classification folder format, because Waterbirds has image-level labels and no bounding boxes.

## Results

| Model | Overall accuracy | Best group | Worst group | Robustness gap |
| --- | --- | --- | --- | --- |
| ResNet-50 | 86.31% | 98.76% | 67.60% | 31.16% |
| ResNet-18 | 84.93% | 99.29% | 48.13% | 51.16% |
| YOLO11m-cls | 64.52% | 98.00% | 7.94% | 90.06% |

Accuracy by slice:

| Slice | ResNet-18 | ResNet-50 | YOLO11m-cls |
| --- | --- | --- | --- |
| landbird_on_land | 99.29% | 98.76% | 98.00% |
| landbird_on_water | 79.16% | 76.98% | 40.71% |
| waterbird_on_land | 48.13% | 67.60% | 7.94% |
| waterbird_on_water | 91.59% | 94.08% | 87.07% |

The hardest slice for every model is waterbird_on_land: a land background pushes the prediction towards "landbird".

## Interventions

Two stress tests, using a central box as an approximate bird region: **background blur** (keep the bird, blur the rest) and **foreground mask** (hide the bird, keep the background).

| Model | Setting | Overall | Worst group | Robustness gap |
| --- | --- | --- | --- | --- |
| ResNet-18 | Original | 84.74% | 49.07% | 50.14% |
| ResNet-18 | Background blur | 89.09% | 47.66% | 51.76% |
| ResNet-18 | Foreground mask | 58.51% | 13.40% | 83.06% |
| ResNet-50 | Original | 86.76% | 69.78% | 28.98% |
| ResNet-50 | Background blur | 87.54% | 80.22% | 13.31% |
| ResNet-50 | Foreground mask | 53.94% | 13.53% | 80.89% |
| YOLO11m-cls | Original | 64.52% | 7.94% | 90.06% |
| YOLO11m-cls | Background blur | 52.90% | 23.68% | 74.45% |
| YOLO11m-cls | Foreground mask | 56.32% | 2.65% | 95.05% |

- Blurring the background raised ResNet-50's worst group from 69.8% to 80.2% and halved its robustness gap.
- For YOLO11m-cls, blur lifted waterbird_on_land from 7.9% to 79.8%, but dropped landbird_on_land from 98.0% to 61.6%: the land background was doing much of the work in both directions.
- With the bird masked, all models still scored above 94% on landbird_on_land, so the background alone is often enough on bias-aligned images.

## Attention-Bias Score (ABS)

To go beyond a few Grad-CAM examples, I defined an Attention-Bias Score on Grad-CAM heatmaps for the two ResNets, computed on 400 balanced test images (100 per slice):

`ABS = 1 - (Grad-CAM saliency inside the bird region / total saliency)`

| Model | Accuracy (400 images) | Mean ABS | ABS on waterbird_on_land |
| --- | --- | --- | --- |
| ResNet-18 | 77.25% | 0.501 | 0.550 |
| ResNet-50 | 79.50% | 0.512 | 0.559 |

Both models place about half of their saliency outside the bird, and more on the hardest slice. ResNet-50 does not ignore the background, it uses bird and context more robustly.

## Limitations and next steps

- The bird region is a central box, not a segmentation mask, so ABS and the interventions are estimates.
- Training used a fixed 5-epoch budget, which is fair across models but not tuned for peak accuracy.
- Next: segmentation-based masks, ABS on the full test set, and mitigation such as group-balanced sampling, background randomisation and Group DRO.

## References

- He et al., Deep Residual Learning for Image Recognition, CVPR 2016.
- Selvaraju et al., Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization, ICCV 2017.
- Sagawa et al., Distributionally Robust Neural Networks for Group Shifts, ICLR 2020.
- Ultralytics YOLO documentation, image classification models.
