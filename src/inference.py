import torch
import torch.nn.functional as F
from dataloader import val_transform
from PIL import Image
import matplotlib.pyplot as plt
from model import FoodClassifier
import os

MODEL_PATH = "models/food_classifier_v7_polished.pth"
IMAGE_PATH = "pics/jelly_meat.png"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = [] 

def load_classes(dataset_path="data/food-101"):
    if os.path.exists(dataset_path):
        return sorted([d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))])
    else:
        print("Data folder is not found! Using plugs.")
        return [f"Class_{i}" for i in range(107)]

def predict_image(image_path, model, topk=5):
    image = Image.open(image_path).convert('RGB')
    input_tensor = val_transform(image).unsqueeze(0)
    input_tensor = input_tensor.to(DEVICE)
    
    model.eval()
    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = F.softmax(logits, dim=1)
        top_probs, top_indices = torch.topk(probabilities, topk)
        
    return top_probs.cpu().numpy()[0], top_indices.cpu().numpy()[0], image

def main():
    global CLASS_NAMES
    CLASS_NAMES = load_classes()
    
    if len(CLASS_NAMES) != 107:
        print(f"Found {len(CLASS_NAMES)} classes. Check path to data.")
    print(f"Loading model from {MODEL_PATH}...")
    model = FoodClassifier(num_classes=107).to(DEVICE)
    
    try:
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    if not os.path.exists(IMAGE_PATH):
        print(f"Image is not found: {IMAGE_PATH}")
        return

    probs, indices, original_image = predict_image(IMAGE_PATH, model, topk=5)

    print("\n" + "="*30)
    print(f"PREDICTION FOR: {IMAGE_PATH}")
    print("="*30)
    
    for i in range(len(probs)):
        class_name = CLASS_NAMES[indices[i]]
        confidence = probs[i] * 100
        print(f"{i+1}. {class_name:<20} | {confidence:.2f}%")

    plt.imshow(original_image)
    plt.title(f"Prediction: {CLASS_NAMES[indices[0]]} ({probs[0]*100:.1f}%)")
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    main()