# Use case

This repo contains code to train a model (currently based on RandomForest) to classify animal pictures.

## Setup

Create a venv in the Terminal with 
```bash
python -m venv venv
```

Activate venv with
```bash
venv\Scripts\activate
```

Install requirements with
```bash
pip install -r requirements.txt
```

After this you should have all imports.

## Usage

Run the main-class with
```bash
python main.py
```

This can take a few minutes so don't worry.
After running the code you should get model.p file - this is your trained model.

Now you can find out how good the model works with examples from you - for this you have to change the image path in infer.py to your wanted image.
When you can run the code with
```bash
python infer.py
```
This takes also a little time - the result get printed in the terminal.