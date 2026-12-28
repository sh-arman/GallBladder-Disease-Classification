# GallBladder-Disease-Classification

Classifies gallbladder ultrasound images into nine classes with a CNN trained from scratch in TensorFlow.

This is an earlier version of the model in the paper [GallNet: An Explainable Deep Learning Model for Multi-Class Gallbladder Disease Classification Using Ultrasound Imaging](https://doi.org/10.21203/rs.3.rs-7625399/v1). The Grad-CAM and SHAP analysis in the paper is not included in this notebook.

![Workflow diagram from the paper](https://github.com/user-attachments/assets/4c722878-c759-4aba-92f9-e169fcf38ef7)

## Files

- `gallbladder-disease-classification.ipynb`: dataset exploration, training, evaluation and sample predictions. The cell marked `#Model Main Code` trains the reported model. The EfficientNetB4 cell before it is an alternative with no saved results.
- `Dataset Link.txt`: dataset source

## Setup

The notebook was written for Kaggle with a GPU. Download the [Gallblader Diseases Dataset](https://data.mendeley.com/datasets/r6h24d2d3y/2) from Mendeley Data and set the dataset paths. The exploration cells use `/kaggle/input/rawdataset/Gallblader Diseases Dataset` and the training cells use `/kaggle/input/Gallblader Diseases Dataset`. The training cells expect images at `<class>/<class>/*.jpg`.

To run elsewhere, install the dependencies:

```bash
pip install -r requirements.txt
```

Versions are unpinned because the original environment was not recorded.

## Usage

Set the paths, then run the `#Model Main Code` cell and the cells after it. The best model by validation accuracy is saved as `best_model.keras`.

## Method

Images are resized to 224x224 and split 80/10/10 into training, validation and test sets, stratified by class. The model has four convolutional blocks and two dense layers before the output. Class weights are computed but not passed to `model.fit`.

## Results

The saved run reports 98% accuracy on the 1,070 test images. Per-class precision, recall and F1 are in the notebook.

## Limitations

- Images are split without grouping by patient. If a patient has several images, they can appear in both training and test sets.
- Some images contain arrows and scanner text that the model could learn from.
- Results come from one run, with no external test set.
- Trained weights are not included.
- This is research code, not a diagnostic tool.

## License

Apache License 2.0. See [LICENSE](LICENSE).
