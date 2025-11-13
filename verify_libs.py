import PIL, cv2, yaml, tqdm, rich
from PIL import Image
import numpy as np

img = Image.fromarray((np.random.rand(128,128,3)*255).astype('uint8'))
img.resize((64,64)).convert('RGB')
print("PIL/NumPy OK; OpenCV version:", cv2.__version__)
