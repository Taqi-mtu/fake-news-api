from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import torch
import torch.nn as nn
from transformers import RobertaModel, RobertaTokenizer

# --- DEFINE THE MODEL ARCHITECTURE ---
class RobertaClassifier(nn.Module):
    def __init__(self, n_classes):
        super(RobertaClassifier, self).__init__()
        self.bert = RobertaModel.from_pretrained('roberta-base')
        self.dropout = nn.Dropout(p=0.3)
        self.classifier = nn.Linear(self.bert.config.hidden_size, n_classes)

    def forward(self, input_ids, attention_mask):
        bert_output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        pooled_output = bert_output.pooler_output
        output = self.dropout(pooled_output)
        logits = self.classifier(output)
        return logits

app = Flask(__name__)
CORS(app)

try:
    device = torch.device("cpu")
    model = RobertaClassifier(n_classes=6)
    model.load_state_dict(torch.load('best_model_state_liar.bin', map_location=device))
    model.to(device)
    model.eval()
    tokenizer = joblib.load('roberta_tokenizer.pkl')
    print("PyTorch model and tokenizer loaded successfully!")
except Exception as e:
    print(f"Error loading files: {e}")
    model = None
    tokenizer = None

@app.route('/predict', methods=['POST'])
def predict():
    if not model or not tokenizer:
        return jsonify({'error': 'Model or tokenizer not loaded. Check server logs.'}), 500
    try:
        data = request.get_json()
        text_to_predict = data['text']
        encoding = tokenizer.encode_plus(
            text_to_predict, add_special_tokens=True, max_length=256,
            return_token_type_ids=False, padding='max_length', truncation=True,
            return_attention_mask=True, return_tensors='pt',
        )
        input_ids = encoding['input_ids'].to(device)
        attention_mask = encoding['attention_mask'].to(device)
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            _, prediction_index = torch.max(outputs, dim=1)
        prediction = 0 if prediction_index.item() <= 2 else 1
        return jsonify({'prediction': prediction})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)