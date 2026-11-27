import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image, ImageOps
import matplotlib.pyplot as plt


# Код з другого файлу для визначення моделі
class SimpleNet(nn.Module):
    def __init__(self):
        super(SimpleNet, self).__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)
    
    def forward(self, x):
        x = x.view(-1, 784)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


# Завантажуємо модель, яку навчали в другому файлі
model = SimpleNet()
model.load_state_dict(torch.load('mnist_model.pth', weights_only=True))

# Переводимо модель у режим оцінки
model.eval()


def load_image(image_path):
    raw_img = Image.open(image_path)  # Зберігаємо оригінал для показу
    img = raw_img.convert('L')
    img = img.resize((28, 28), Image.Resampling.LANCZOS)
    img = ImageOps.invert(img)
    
    # Код трансформації як в інших файлах
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    img_tensor = transform(img)
    img_tensor = img_tensor.unsqueeze(0)
    return img_tensor, raw_img


def predict(image_path):
    img_tensor, original_img = load_image(image_path)
    
    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = F.softmax(outputs, dim=1)
        predicted_digit = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][predicted_digit].item() * 100

        print(f"Передбачена цифра: {predicted_digit} ({confidence:.2f}%)\n")

        # Показуємо оригінальну та перетворену картинки і відповідь у процентах
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        
        axes[0].imshow(original_img)
        axes[0].set_title("Оригінальна картинка")
        axes[0].axis('off')
        
        axes[1].imshow(img_tensor.squeeze().numpy(), cmap='gray')
        axes[1].set_title(f"Після трансформації\nЦифра: {predicted_digit} ({confidence:.2f}%)")
        axes[1].axis('off')
        
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    predict("my_digit.png")
