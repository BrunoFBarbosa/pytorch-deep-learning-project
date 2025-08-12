# PyTorch Deep Learning Computer Vision Model

Project created to experiment with PyTorch and Deep Learning concepts applied to computer vision on a multi-class classification problem.

This project builds a Convolutional Neural Network (CNN) model based on the [TinyVGG](https://poloclub.github.io/cnn-explainer/) architucture.

![TinyVGG Model From CNN Explainer's Website](./images/cnn_image.png)
*TinyVGG Model From CNN Explainer's Website*

The model is trained using the [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) dataset and should be able to classify 10 different types of images: Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship and Truck.

![CIFAR-10 Dataset](./images/cifar_example.png)
*Examples of images from the CIFAR-10 Dataset*

# Model's Accuracy

The model was trained for 30 epochs using a learing rate of `0.01` and [data augmentation](https://docs.pytorch.org/vision/main/transforms.html#auto-augmentation). It achieved about 61.14% accuracy on the test data:

![Model's accucary after training](./images/training_data.png)
*Accuracy of 61.14% on Epoch 30*

![Model's training curves](./images/training_curves.png)
*Loss and Accuracy curves during training*

# Installation

## Prerequisites

### PyTorch

This project uses PyTorch version 2.6.0+cu126 running on a Windows 11 CUDA-capable system

In order to install PyTorch, please refer to the official documentation for your system [here](https://pytorch.org/get-started/locally/)

### Additional Libraries

- [Matplotlib](https://matplotlib.org/stable/install/index.html)
- [tqdm](https://github.com/tqdm/tqdm?tab=readme-ov-file#installation)
- [PIL](https://pillow.readthedocs.io/en/latest/installation/basic-installation.html)

### Project's Structure

| File            | Description |
| -----------     | ----------- |
| engine.py       | Responsible for the model's training and testing                                             |
| model.py        | Python class representing the TinyVGG architecture                                           |
| train.py        | Script responsible for the model building using the configurations provided                  |
| utils.py        | Script containing auxiliary functions to save a model and plot the test results graph        |
| validation.py   | Script to test the model against new data                                                    |
| /data           | Folder where the CIFAR-10 dataset will be stored                                             |
| /images         | Folder that contains images used in this readme file                                         |
| /models         | Folder where the model will be saved after running train.py                                  |
| /validation     | Folder to put validation images                                                              |
| README.md       | This readme file                                                                             |
### Training The Model

Using the following command will start the model's training

```
python train.py 
```

It will download the CIFAR-10 dataset in `/data` folder, in case it is not present, and start the training based on the hyperparameters set in `train.py`.

To experiment with different values, simply change them in the file:

```
...
# Setup hyperparameters
NUM_EPOCHS = 30
BATCH_SIZE = 32
HIDDEN_UNITS = 10
LEARNING_RATE = 0.01
NUM_WORKERS = 0
...
```

After the training is done, the trained model will be saved in the `/models` folder

### Evaluating The Model Against Unseen Data

Put new images inside the `/validation` folder and change the `validation.py` script to load your trained model:

```
model.load_state_dict(torch.load(f="./models/tinyvgg_model_example.pth"))
```

Run the following command to start the validation:

```
python validation.py
```

For each image in the `/validation` folder, it will present the image and the model's prediction as a title:

![Automobile predicted by the model](./images/validation_example.png)
*An Automobile image predicted as Automobile by the model*

# References
1. [Learn PyTorch](https://www.learnpytorch.io/)
2. [CNN Explainer Website](https://poloclub.github.io/cnn-explainer/)
3. [Image Classification CNN in PyTorch](https://www.youtube.com/watch?v=CtzfbUwrYGI)
4. [CIFAR-10 Dataset](https://www.cs.toronto.edu/~kriz/cifar.html)