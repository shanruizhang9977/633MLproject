# Run once with the project environment and HF_HOME set, on a host with internet.
import timm
from transformers import AutoModel, AutoTokenizer
print('Downloading tokenizer and text encoder...')
AutoTokenizer.from_pretrained('distilbert-base-uncased')
AutoModel.from_pretrained('distilbert-base-uncased')
print('Downloading pretrained ResNet50...')
timm.create_model('resnet50', pretrained=True)
print('Model caches are ready.')
