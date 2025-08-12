import matplotlib.pyplot as plt
import torch
import model
import glob
from torchvision.transforms import v2
from PIL import Image

# need to transform the image so it is similar to what the model was trained for
new_transform = v2.Compose([
   v2.Resize((32, 32)),
   v2.ToImage(),
   v2.ToDtype(torch.float32, scale=True),
   v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

def load_image(image_path):
    """Auxiliary function to load and transform an image.

  Args:
    image_path: A Path containing an image (e.g ./validation/image1.jpg)

  Returns:
    A tuple of images, where image[0] is the original image and image[1] is the transformed image
  """
    original_image = Image.open(image_path)
    transformed_image = new_transform(original_image)
    transformed_image = transformed_image.unsqueeze(0)
    return original_image, transformed_image

device = "cuda" if torch.cuda.is_available() else "cpu"

model = model.TinyVGG(3, 10, 10).to(device)

# Load in the saved state_dict()
model.load_state_dict(torch.load(f="./models/tinyvgg_model_example.pth"))

# Send model to device
loaded_model = model.to(device)

class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

image_paths = [f for f in glob.glob("./validation/*.jpg")]
images = [load_image(img) for img in image_paths]

loaded_model.eval()
with torch.no_grad():
    # image[0] is the original image, image[1] is the processed image
    for image in images:
        output = loaded_model(image[1].to(device))
        _, predicted = torch.max(output, 1)
        
        plt.imshow(image[0])
        plt.axis("off")
        plt.title(f'{class_names[predicted.item()]}'.capitalize(), fontsize=20)
        plt.show()
