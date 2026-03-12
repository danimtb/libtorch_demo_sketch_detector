import torch
import torchvision.models as models

# 1. Load your trained model (example using ResNet18)
model = models.resnet18()
# model.load_state_dict(torch.load("sketch_weights.pth"))
model.eval()

# 2. Create a dummy input that matches your model's expected input size
# e.g., Batch Size 1, 3 Channels, 224x224 pixels
example_input = torch.rand(1, 3, 224, 224) 

# 3. Trace the model to create a TorchScript module
traced_script_module = torch.jit.trace(model, example_input)

# 4. Save the model for C++
traced_script_module.save("models/ResNet18.pt")
print("Model exported successfully!")