"""Tag newline-delimited records with the saved refined probe."""
import argparse
import json
import pickle
import sys
from pathlib import Path

from .data import INTENTS
from .features import TransformerFeatures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifact', required=True, help='Path to decoder_head.pkl')
    parser.add_argument('--model', default='models/smollm2-135m')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    path = Path(args.artifact)
    with path.open('rb') as f:
        config = pickle.load(f)
    encoder = TransformerFeatures(args.model, 'decoder', args.device, args.threads, config['max_length'])
    encoder.truncate(config['depth'])
    encoder.all_layers = []
    labels = config.get('labels', INTENTS if path.parent.name == 'clinc' else ['normal', 'anomalous'])
    batch = []

    def emit(texts):
        features = encoder.single(texts, config['depth'], config['pooling'])
        for text, probabilities in zip(texts, config['head'].predict_proba(features)):
            index = int(probabilities.argmax())
            print(json.dumps({'text': text, 'tag': labels[index], 'probabilities': probabilities.tolist()}), flush=True)

    for line in sys.stdin:
        if line.strip():
            batch.append(line.rstrip('\n'))
        if len(batch) >= args.batch_size:
            emit(batch)
            batch.clear()
    if batch:
        emit(batch)


if __name__ == '__main__':
    main()
