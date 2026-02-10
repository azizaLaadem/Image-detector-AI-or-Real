from flask import Flask, render_template, request, jsonify
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import io

app = Flask(__name__)

# Configuration
MODEL_PATH = 'cifake_cnn_final.pth'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================
# ARCHITECTURE CNN (IDENTIQUE AU MODÈLE D'ENTRAÎNEMENT)
# ============================================
class CIFAKE_CNN(nn.Module):
    """Custom CNN for CIFAKE classification - DOIT correspondre exactement au modèle d'entraînement"""
    
    def __init__(self, num_classes=2):
        super(CIFAKE_CNN, self).__init__()
        
        # Convolutional layers (64, 128, 256, 512 comme dans le modèle original)
        self.conv_block1 = self._conv_block(3, 64)
        self.conv_block2 = self._conv_block(64, 128)
        self.conv_block3 = self._conv_block(128, 256)
        self.conv_block4 = self._conv_block(256, 512)
        
        # Global Average Pooling
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
    
    def _conv_block(self, in_channels, out_channels):
        """Convolutional block with BatchNorm and Pooling"""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
    
    def forward(self, x):
        x = self.conv_block1(x)  # 128x128 -> 64x64
        x = self.conv_block2(x)  # 64x64 -> 32x32
        x = self.conv_block3(x)  # 32x32 -> 16x16
        x = self.conv_block4(x)  # 16x16 -> 8x8
        x = self.global_pool(x)  # 8x8 -> 1x1
        x = self.fc(x)
        return x

# ============================================
# INITIALISER ET CHARGER LE MODÈLE
# ============================================
print("Initializing CNN model...")
model = CIFAKE_CNN(num_classes=2)

print(f"Loading model from {MODEL_PATH}...")
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)

# Charger les poids
if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✅ Model loaded from epoch {checkpoint.get('epoch', 'N/A')}")
    if 'metrics' in checkpoint and 'accuracy' in checkpoint['metrics']:
        print(f"   Accuracy: {checkpoint['metrics']['accuracy']:.2f}%")
    elif 'accuracy' in checkpoint:
        print(f"   Accuracy: {checkpoint['accuracy']:.2f}%")
else:
    model.load_state_dict(checkpoint)
    print("✅ Model weights loaded")

model.to(DEVICE)
model.eval()
print(f"🚀 Model ready on {DEVICE}")

# Vérification que les poids sont bien chargés (pas aléatoires)
first_conv_weight = model.conv_block1[0].weight[0, 0, 0, 0].item()
print(f"🔍 Premier poids du modèle: {first_conv_weight:.6f}")
print("   (Si ce nombre n'est pas entre -0.5 et 0.5, les poids sont bien chargés)")

# ============================================
# TRANSFORMATIONS (taille 128x128 comme dans le training)
# ============================================
transform = transforms.Compose([
    transforms.Resize((128, 128)),  # Correspond à IMG_SIZE du training
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'Aucun fichier fourni'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'Fichier vide'}), 400
        
        # Traiter l'image
        img = Image.open(io.BytesIO(file.read())).convert('RGB')
        img_tensor = transform(img).unsqueeze(0).to(DEVICE)
        
        # Prédiction
        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            
        # Extraire les probabilités
        # Classe 0 = REAL, Classe 1 = FAKE (selon le code d'entraînement)
        real_prob = float(probabilities[0][0].item() * 100)
        fake_prob = float(probabilities[0][1].item() * 100)
        
        is_fake = fake_prob > real_prob
        confidence = max(fake_prob, real_prob)
        
        results = {
            'is_fake': is_fake,
            'fake_probability': fake_prob,
            'real_probability': real_prob,
            'confidence': confidence,
            'verdict': 'FAKE (AI Generated)' if is_fake else 'REAL (Authentic)'
        }
        
        print(f"Prediction: {results['verdict']} (Confidence: {confidence:.2f}%)")
        
        return jsonify(results)
    
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/model-info')
def model_info():
    return jsonify({
        'device': str(DEVICE),
        'model_type': 'CIFAKE CNN Classifier',
        'input_size': '128x128',
        'classes': ['Real', 'Fake (AI Generated)']
    })

if __name__ == '__main__':
    print("\n" + "="*50)
    print("🚀 Starting Flask server...")
    print("📍 Open http://localhost:5000 in your browser")
    print("="*50 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)