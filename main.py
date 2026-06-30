from flask import Flask, request, render_template
import torch
import torchvision.transforms as transforms
from PIL import Image
import io

app = Flask(__name__)

# Define the model architecture (matching the saved model)
class FastEyeDiseaseNet(torch.nn.Module):
    def __init__(self, num_classes=4):
        super(FastEyeDiseaseNet, self).__init__()
        self.features = torch.nn.Sequential(
            torch.nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1),
            torch.nn.BatchNorm2d(16),
            torch.nn.ReLU(inplace=True),
            torch.nn.MaxPool2d(kernel_size=2, stride=2),
            torch.nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            torch.nn.BatchNorm2d(32),
            torch.nn.ReLU(inplace=True),
            torch.nn.MaxPool2d(kernel_size=2, stride=2),
            torch.nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            torch.nn.BatchNorm2d(64),
            torch.nn.ReLU(inplace=True),
            torch.nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = torch.nn.Sequential(
            torch.nn.Dropout(0.4),
            torch.nn.Linear(64 * 16 * 16, 128),
            torch.nn.ReLU(inplace=True),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

# Load the model
model = FastEyeDiseaseNet(num_classes=4)
model.load_state_dict(torch.load('best_eye_disease_model.pth', map_location=torch.device('cpu')))
model.eval()

# Define classes
classes = ['normal', 'diabetic_retinopathy', 'glaucoma', 'hypertensive_retinopathy']

# Transform for input image
transform = transforms.Compose([
    transforms.Resize((128, 128)),  # Adjust size to match model
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

@app.route('/')
def index():
    return render_template('upload.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return 'No file uploaded'
    file = request.files['file']
    if file.filename == '':
        return 'No file selected'
    if file:
        image = Image.open(io.BytesIO(file.read())).convert('RGB')
        image = transform(image).unsqueeze(0)
        with torch.no_grad():
            output = model(image)
            probabilities = torch.softmax(output, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            prediction = classes[predicted.item()]
            confidence_score = confidence.item() * 100
        return render_template('result.html', prediction=prediction, confidence=confidence_score)

if __name__ == '__main__':
    app.run(debug=True)
