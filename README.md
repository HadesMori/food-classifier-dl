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
![alt text](public/Food-classifier.png)

# Results
| Model              | Top-1 acc | Top-5 acc | Number of classes |
| -----              | -----     | -----     | -----             |
| Food classifier V0 | 33.3%     | -         | 101               |
| Food classifier V6 | 74.33%    | 90.91%    | 102               |
| Food classifier V7 | 75.78%    | 91.67%    | 107               |

---

This project is intended for educational purposes (Diploma Project). All rights reserved. Commercial use, reproduction, or distribution of this code and model weights without explicit permission is prohibited.
