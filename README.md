<p align="center">
    <img src="public/ShoTam_logo.jpg" alt="logo" width="25%" >
</p>

# ShoTam? 
**ShoTam** is a calorie estimation system built on top of food classifier neural network that was trained on food-101 dataset (extended by 6 ukrainian dishes).

# Tech Stack
Deep learning: Python, PyTorch\
Backend: FastAPI\
Mobile: Kotlin, Retrofit

# Model architecture

<p align="center">
  <img src="public/Food-classifier.png" alt="Model Architecture" width="700">
</p>

# Model Evolution & Training History
Our custom Convolutional Neural Network (CNN) was built from scratch. Throughout the development process, multiple architectural changes and hyperparameter optimizations were tested to achieve the best balance between accuracy and model size. 

*(Note: Versions v4 and v5 were experimental branches testing alternative activation functions and input sizes. Since they did not yield stable improvements, they were excluded from the final production pipeline).*

| Version | Focus | Epochs | Top-1 Acc | Top-5 Acc | Size (MB) | Classes | Key Changes | Results |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **v0** | Baseline CNN Prototype | 5 | 33.30% | - | 202 | 101 | Built a simple CNN with 2-3 layers (Conv + ReLU + MaxPool) and one Fully Connected layer at the end. | Very low accuracy. The network failed to capture complex food features and got stuck on primitive patterns. |
| **v1** | Deepening the Architecture | 10 | 46.80% | - | 34 | 101 | Increased the number of conv blocks to 4-5. Increased the number of filters in each subsequent layer to recognize complex textures. | Training accuracy increased significantly, but validation accuracy remained low. Clear **overfitting** issue emerged. |
| **v2** | Overfitting Mitigation | 30 | 65.50% | - | 34 | 101 | Added `Batch Normalization` after each conv layer. Added `Dropout` (p=0.3-0.5) to the FC layers to prevent reliance on specific neurons. | The gap between training and validation accuracy decreased significantly. The model showed more stable results on unseen data. |
| **v3** | Data Augmentation | 30 | 70.10% | - | 77 | 101 | Implemented the `TrivialAugment` module to artificially expand the training dataset and add variance. | Made the model much more robust to different lighting and camera angles. Overall accuracy steadily increased. |
| **v6** | Residual Blocks & LR Optimization | 30 | 74.33% | 90.91% | 44 | 102 | Major architecture overhaul: replaced standard conv layers with **Residual blocks** (skip connections) to solve the vanishing gradient problem. Applied an optimal optimizer and LR Scheduler. | Reduced model size (from 77MB to 44MB) while improving learning capacity. Top-1 crossed 74%, and Top-5 reached nearly 91%. |
| **v7** | Final Production Model | 82 | 75.78% | 91.67% | 44 | 107 | Final training run on the complete dataset using the best discovered hyperparameters and architecture. Added 5 new classes. | Obtained the final, optimized weights providing the best accuracy and performance for inference. |

## Key Takeaways
1. Transitioning from a plain CNN to a ResNet-like architecture with skip connections (in v6) drastically reduced the model size while boosting accuracy.
2. The final model achieves **91.67% Top-5 accuracy**, meaning that even when the network doesn't guess the food correctly on the first try, the correct answer is almost always within the top 3-5 alternative predictions.

# Error Analysis: Top-10 Confusions

To better understand the model's limitations and behavior, we analyzed the validation results using a truncated Confusion Matrix. Since our dataset contains 107 classes, visualizing the entire matrix would be unreadable. Instead, we focused on the **Top 10 most frequently confused classes**.

<p align="center">
  <img src="public/top_confusions.png" alt="Top-10 Confusion Matrix" width="700">
</p>

## Analysis of the Misclassifications
As seen in the matrix above, the model's errors are highly logical and mostly occur between dishes with significant visual similarities:

1. **Steak vs. Filet Mignon vs. Pork Chop:** 
   This is the most challenging cluster for the network. The model misclassified `Filet mignon` as `Steak` 42 times, and `Steak` as `Filet mignon` 27 times. `Pork chop` also gets mixed into this group. This is expected, as grilled meats often share the same color palette, grill marks, and plate presentation.
2. **Chocolate Cake vs. Chocolate Mousse:** 
   The model confused these two desserts symmetrically (20 times in each direction). Both share a dark brown color and smooth texture, making them difficult to distinguish without structural context.
3. **Apple Pie vs. Bread Pudding:**
   The network misclassified `Apple pie` as `Bread pudding` 20 times. Both are baked desserts with golden-brown crusts, often served in similar portions.

The errors made by the final v7 model are "human-like" mistakes based on genuine visual ambiguity. This highlights the importance of our **Top-3/Top-5 accuracy metrics** — while the model might struggle to confidently pick the exact type of grilled meat or chocolate dessert as the #1 choice, the correct label is almost always present in the alternative predictions.

# Classification Report: Best vs Worst Performing Classes

To evaluate the model beyond global accuracy, we analyzed the per-class F1-scores. This highlights the architectural strengths and identifies classes that lack distinguishing features.

### Top-5 Best Performing Classes
*(These dishes have distinct shapes, unique colors, or rigid structures)*
* **Edamame**: F1-Score: 0.98
* **Spaghetti Carbonara**: F1-Score: 0.93
* **Oysters:** F1-Score: 0.93
* **Miso Soup:** F1-Score: 0.92
* **Hot and Sour Soup:** F1-Score: 0.90

### Top-5 Worst Performing Classes
*(These dishes are highly unstructured, share ingredients, or are visually amorphous)*
* **Chocolate Mousse:** F1-Score: 0.56
* **Apple Pie:** F1-Score: 0.55
* **Foie Gras:** F1-Score: 0.53
* **Pork chop:** F1-Score: 0.49 *(Frequently confused with steak)*
* **Steak:** F1-Score: 0.44 *(The hardest class; heavily depends on lighting and plating, making it visually identical to other grilled meats)*

# Expectations vs Reality

Deep learning models "see" differently than humans. To demonstrate this, we extracted a random grid of Edge Cases directly from our validation loop. 

**Top Row (Green):** Complex cases where the model successfully identified the dish (Nachos, Clam chowder, Hot dog, Lobster bisque) despite tricky lighting, messy plating, or close-up angles.

**Bottom Row (Red):** Incorrect predictions. As seen below, the model's failures are highly rational and explainable:
  * **Bruschetta classified as Pizza** — both feature a baked bread base topped with red tomatoes/sauce and melted cheese or oil.
  * **Churros classified as Cannoli** — both are tubular, golden-brown fried dough pastries.
  * **Chocolate cake classified as Prime rib** — the dark, dense texture of the cake with glossy chocolate drippings visually mimics a dark cut of meat with savory juices/gravy.

<p align="center">
  <img src="public/edge_cases.png" alt="Edge Cases - Expectations vs Reality" width="800">
</p>

---

This project is intended for educational purposes (Diploma Project). All rights reserved. Commercial use, reproduction, or distribution of this code and model weights without explicit permission is prohibited.
