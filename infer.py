from img2vec_pytorch import Img2Vec
from PIL import Image
import pickle

#class for testing the model on a single image
print("preparing image...")

with open('./model.p', 'rb') as f:
    model = pickle.load(f)

img2vec = Img2Vec()
image_path = r"schaf1.jpg"
img = Image.open(image_path)
features = img2vec.get_vec(img)
pred = model.predict([features])
print(pred)