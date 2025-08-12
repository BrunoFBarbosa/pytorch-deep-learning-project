import torch, torchvision
import engine, model, utils
from torchvision.transforms import v2
from torch.utils.data import DataLoader

# Setup hyperparameters
NUM_EPOCHS = 30
BATCH_SIZE = 32
HIDDEN_UNITS = 10
LEARNING_RATE = 0.01
NUM_WORKERS = 0

# Setup directories

train_dir = "./data"
test_dir = "./data"

# Setup target device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
# Create transforms
train_data_transform = v2.Compose([
   v2.ToImage(),
   v2.AutoAugment(v2.AutoAugmentPolicy.CIFAR10),
   v2.ToDtype(torch.float32, scale=True),
   v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

test_data_transform = v2.Compose([
   v2.ToImage(),
   v2.ToDtype(torch.float32, scale=True),
   v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

# Create DataLoaders
train_data = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=train_data_transform)
test_data = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=test_data_transform)

# Get class names
class_names = train_data.classes

# Turn images into data loaders
train_dataloader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS
)
test_dataloader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False, # test data dont need to be shuffled
    num_workers=NUM_WORKERS
)

# Create model
model = model.TinyVGG(
    input_shape=3, # Red, Green and Blue color channels
    hidden_units=HIDDEN_UNITS,
    output_shape=len(class_names)
).to(device) # pass the model to device

# Set loss and optimizer
loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(),
                            lr=LEARNING_RATE)

# Start training

model_results = engine.train(model=model,
            train_dataloader=train_dataloader,
            test_dataloader=test_dataloader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            epochs=NUM_EPOCHS,
            device=device)

utils.save_model(model=model,
                 target_dir="models",
                 model_name="tinyvgg_model-1.pth")

# Plot results
utils.plot_loss_curves(model_results)