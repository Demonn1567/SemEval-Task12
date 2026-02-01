#!/usr/bin/env python3
"""
SemEval 2026 Task 12: Abductive Event Reasoning (AER)
Quick-Start Script for Testing Phase

Usage:
    python quick_start_aer.py --model qwen2-7b --data-dir ./semeval2026-task12-dataset --output predictions.jsonl
    python quick_start_aer.py --api openai --api-key YOUR_KEY --data-dir ./semeval2026-task12-dataset
"""

import os
import sys
import json
import argparse
import time
import re
from typing import List, Dict, Optional, Any
from dataclasses import dataclass
from collections import defaultdict

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from tqdm import tqdm
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Run: pip install torch transformers tqdm bitsandbytes accelerate")
    sys.exit(1)


# ============================================================================
# DATA HANDLING
# ============================================================================

def load_jsonl(filepath: str) -> List[Dict]:
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data

def load_json(filepath: str) -> Any:
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_jsonl(data: List[Dict], filepath: str):
    with open(filepath, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

@dataclass
class AERDataset:
    questions: List[Dict]
    docs: Dict[int, Dict]
    
    @classmethod
    def from_directory(cls, data_dir: str) -> 'AERDataset':
        questions = load_jsonl(os.path.join(data_dir, 'questions.jsonl'))
        docs_raw = load_json(os.path.join(data_dir, 'docs.json'))
        docs = {item['topic_id']: item for item in docs_raw} if isinstance(docs_raw, list) else docs_raw
        return cls(questions=questions, docs=docs)
    
    def __len__(self):
        return len(self.questions)
    
    def get_instance(self, idx: int) -> Dict:
        q = self.questions[idx]
        topic_docs = self.docs.get(q['topic_id'], {'docs': []})
        return {'question': q, 'docs': topic_docs.get('docs', []), 'topic': topic_docs.get('topic', '')}


# ============================================================================
# PROMPTS
# ============================================================================

def build_context(docs: List[Dict], max_docs: int = 10, max_words: int = 500) -> str:
    parts = []
    for i, doc in enumerate(docs[:max_docs]):
        title = doc.get('title', f'Document {i+1}')
        content = doc.get('content', doc.get('snippet', ''))
        words = content.split()
        if len(words) > max_words:
            content = ' '.join(words[:max_words]) + '...'
        parts.append(f"[Document {i+1}: {title}]\n{content}")
    return "\n\n".join(parts)

def build_prompt(instance: Dict, max_docs: int = 8, max_words: int = 400) -> str:
    q = instance['question']
    docs = instance['docs']
    
    prompt = """You are an expert in causal reasoning. Identify the most plausible direct cause(s) of the event.

Rules:
1. Cause must precede the event temporally
2. Focus on DIRECT causation
3. One or more options may be correct
4. Output ONLY the letter(s), comma-separated (e.g., "A" or "A,B")

"""
    if docs:
        prompt += f"=== Context ===\n{build_context(docs, max_docs, max_words)}\n\n"
    
    prompt += f"""=== Event ===
{q['target_event']}

=== Options ===
A. {q['option_A']}
B. {q['option_B']}
C. {q['option_C']}
D. {q['option_D']}

Answer:"""
    return prompt


# ============================================================================
# EVALUATION
# ============================================================================

def parse_prediction(text: str) -> set:
    text = text.strip().upper()
    valid = {'A', 'B', 'C', 'D'}
    
    if ',' in text:
        found = set()
        for p in text.split(','):
            for opt in valid:
                if opt in p.strip():
                    found.add(opt)
        if found:
            return found
    
    found = set()
    for opt in valid:
        if re.search(rf'\b{opt}\b', text) or text.startswith(opt):
            found.add(opt)
    
    if not found:
        for char in text:
            if char in valid:
                return {char}
    return found

def calculate_score(pred: set, gold: set) -> float:
    if not pred:
        return 0.0
    if pred == gold:
        return 1.0
    if pred.issubset(gold):
        return 0.5
    return 0.0

def evaluate(predictions: List[str], gold_answers: List[str]) -> Dict:
    scores = []
    for pred, gold in zip(predictions, gold_answers):
        p = parse_prediction(pred)
        g = set(a.strip().upper() for a in gold.split(','))
        scores.append(calculate_score(p, g))
    return {
        'average_score': sum(scores) / len(scores),
        'full_match': sum(1 for s in scores if s == 1.0),
        'partial_match': sum(1 for s in scores if s == 0.5),
        'incorrect': sum(1 for s in scores if s == 0.0),
        'total': len(scores)
    }


# ============================================================================
# MODELS
# ============================================================================

class LocalModel:
    MODELS = {
        'qwen2-7b': 'Qwen/Qwen2-7B-Instruct',
        'qwen2-72b': 'Qwen/Qwen2-72B-Instruct',
        'llama3-8b': 'meta-llama/Meta-Llama-3-8B-Instruct',
        'llama3-70b': 'meta-llama/Meta-Llama-3-70B-Instruct',
        'mistral-7b': 'mistralai/Mistral-7B-Instruct-v0.3',
        'mixtral-8x7b': 'mistralai/Mixtral-8x7B-Instruct-v0.1',
    }
    
    def __init__(self, model_key: str, quantize: bool = True):
        self.model_path = self.MODELS.get(model_key, model_key)
        print(f"Loading {self.model_path}...")
        
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16
        ) if quantize else None
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if not quantize else None
        )
        self.model.eval()
        print("Model loaded!")
    
    def predict(self, prompt: str, max_tokens: int = 50) -> str:
        if hasattr(self.tokenizer, 'apply_chat_template'):
            formatted = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True
            )
        else:
            formatted = prompt
        
        inputs = self.tokenizer(formatted, return_tensors="pt").to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs, max_new_tokens=max_tokens, do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id
            )
        
        new_tokens = outputs[0][inputs['input_ids'].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


class OpenAIModel:
    def __init__(self, api_key: str, model: str = "gpt-4-turbo-preview"):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key)
        self.model = model
    
    def predict(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are an expert in causal reasoning. Answer with only the letter(s)."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=50, temperature=0.1
        )
        return response.choices[0].message.content.strip()


class AnthropicModel:
    def __init__(self, api_key: str, model: str = "claude-sonnet-4-20250514"):
        import anthropic
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
    
    def predict(self, prompt: str) -> str:
        response = self.client.messages.create(
            model=self.model, max_tokens=100,
            messages=[{"role": "user", "content": prompt}]
        )
        return response.content[0].text.strip()


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def run_inference(model, dataset: AERDataset, max_docs: int = 8) -> List[Dict]:
    results = []
    for i in tqdm(range(len(dataset)), desc="Processing"):
        instance = dataset.get_instance(i)
        q = instance['question']
        prompt = build_prompt(instance, max_docs=max_docs)
        raw = model.predict(prompt)
        parsed = parse_prediction(raw)
        
        results.append({
            'id': q.get('id', f'q-{i}'),
            'topic_id': q.get('topic_id'),
            'prediction': ','.join(sorted(parsed)) if parsed else 'A',
            'raw_prediction': raw,
            'golden_answer': q.get('golden_answer')
        })
    return results


def main():
    parser = argparse.ArgumentParser(description='SemEval 2026 Task 12: AER')
    parser.add_argument('--data-dir', default='./semeval2026-task12-dataset', help='Dataset directory')
    parser.add_argument('--split', default='test', choices=['train', 'dev', 'test'], help='Data split')
    parser.add_argument('--model', default='qwen2-7b', help='Local model key or HF path')
    parser.add_argument('--api', choices=['openai', 'anthropic'], help='Use API instead of local model')
    parser.add_argument('--api-key', help='API key')
    parser.add_argument('--api-model', help='Specific API model name')
    parser.add_argument('--output', default='predictions.jsonl', help='Output file')
    parser.add_argument('--max-docs', type=int, default=8, help='Max documents per question')
    parser.add_argument('--no-quantize', action='store_true', help='Disable quantization')
    args = parser.parse_args()
    
    # Load data
    data_path = os.path.join(args.data_dir, f'{args.split}_data')
    print(f"Loading data from {data_path}...")
    dataset = AERDataset.from_directory(data_path)
    print(f"Loaded {len(dataset)} instances")
    
    # Initialize model
    if args.api:
        if not args.api_key:
            print("Error: --api-key required for API mode")
            sys.exit(1)
        if args.api == 'openai':
            model = OpenAIModel(args.api_key, args.api_model or "gpt-4-turbo-preview")
        else:
            model = AnthropicModel(args.api_key, args.api_model or "claude-sonnet-4-20250514")
    else:
        model = LocalModel(args.model, quantize=not args.no_quantize)
    
    # Run inference
    results = run_inference(model, dataset, max_docs=args.max_docs)
    
    # Evaluate if gold answers available
    if results[0].get('golden_answer'):
        preds = [r['prediction'] for r in results]
        golds = [r['golden_answer'] for r in results]
        metrics = evaluate(preds, golds)
        print(f"\n=== Results ===")
        print(f"Average Score: {metrics['average_score']:.4f}")
        print(f"Full Match: {metrics['full_match']}/{metrics['total']}")
        print(f"Partial Match: {metrics['partial_match']}/{metrics['total']}")
    
    # Save submission
    submission = [{'id': r['id'], 'prediction': r['prediction']} for r in results]
    save_jsonl(submission, args.output)
    print(f"\nSubmission saved to: {args.output}")
    
    # Also save full results
    full_output = args.output.replace('.jsonl', '_full.jsonl')
    save_jsonl(results, full_output)
    print(f"Full results saved to: {full_output}")


if __name__ == '__main__':
    main()
